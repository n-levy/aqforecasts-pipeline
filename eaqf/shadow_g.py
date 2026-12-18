"""Shadow series G: the paper's pooled recalibration of CAMS-MOS, computed daily but NOT published or scored publicly.

G (protocol 2ehj9 v1.6 §3): per pollutant and slot, an ordinary least-squares fit of (obs - MOS) on {1, RAW, MOS},
pooled over all sampling points, on the records whose valid time lies in [t - 30 d - 48 h, t - 48 h), refitted for
every target time t, ridge 1e-6; forecast = MOS + fitted value. RAW is the CAMS regional ensemble mean within 40 km
(weights exp(-d / 20 km)) from the private archive bucket (aqforecasts-archive, `raw40_mean`).
`pooled_rolling` below is a line-by-line copy of the registered implementation
(review_v02_analyses.pooled_rolling, aqf commit eee4770; deposited with OSF 2ehj9) that also returns the coefficients,
the window size and whether the fallback was used. Fallback: a window with fewer than 200 records (or a singular
matrix) uses one fit on every history record (in the paper: on the whole training year).

Why a shadow series: RAW of issue day D is collected by the archive after the lock deadline (14:00 UTC on D), so G
cannot be locked on D (planning/agent_reports/live_contender_G_report_2026-12-03_v1.md). This module computes G for a
locked day once RAW exists, from the lock's own inputs: the locked CAMS slot table of D (CAMS-MOS, variant "mos"
only, one value per station, pollutant, slot and valid time asserted), the slot tables of D-32 ... D-1, and the
frozen observations D-33 ... D-3 plus the lock-time tail stored with the lock. Since the lock's RAW step
(protocol v1, contender PR30 = G), a day whose lock holds G with complete RAW is skipped here (nothing written); the
shadow series covers only days locked without G or with incomplete RAW, computed after the fact and never scored.

RAW availability is recorded, never imputed:
  * a target row without RAW for issue D gets no G value (raw_available = False);
  * history records without RAW are left out of the fit; the manifest lists the history issue days without RAW;
  * if RAW of issue D is still missing RAW_WAIT_HOURS after the end of D, the day is written with status
    "raw_missing" and no G values, so the record shows the gap instead of silently skipping it.

Storage (pipeline bucket; never published, never released, not read by score, board or publish):
  shadow/YYYY/MM/DD/shadow_g_<D>.csv and manifest_shadow_g_<D>.json   (dryrun/shadow/... in dry-run mode)
  shadow_inputs/raw40/raw40_<day>.parquet   compact RAW extract of one archive day (4 pollutants, leads 16/24/40/48),
                                            made once from the archive file after checking its SHA-256 against the
                                            archive manifest.
The archive bucket is read with ARCHIVE_R2_ACCESS_KEY_ID / ARCHIVE_R2_SECRET_ACCESS_KEY (read-only token; falling
back to the pipeline's R2 keys) and ARCHIVE_R2_BUCKET (default aqforecasts-archive); same R2_ACCOUNT_ID.

Usage: python -m eaqf.shadow_g --catch-up [--since YYYY-MM-DD] [--dry-run]
       python -m eaqf.shadow_g --date YYYY-MM-DD [--dry-run]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import capture_cams, capture_eea, contender, locking, obs_freeze, store, timeutil

LAT, WIN, OLS_MIN_ROWS, RIDGE = 48, 30, 200, 1e-6       # review_v02_analyses: LAT, WIN; paper: OLS_MIN_ROWS = 200
FEATS = ["raw_mean", "mos"]
LEAD_OF_SLOT = {s: lead for lead, s in capture_cams.SLOT_OF_LEAD.items()}
RAW_VARIABLES = ("no2", "o3", "pm10", "pm25")
RAW_WAIT_HOURS = 48
DEFAULT_SINCE = dt.date(2026, 12, 1)
TIME_DTYPE = timeutil.TIME_DTYPE       # every time key of the joins below (issue_time, target_time)
RAW_COLUMNS = ["cams_station_id", "pollutant", "issue_time", "lead", "raw_mean"]
COLUMNS = ["issue_date", "station_id", "cams_station_id", "pollutant", "slot", "target_time_utc", "cams_mos_ugm3",
           "raw40_ugm3", "raw_available", "g_ugm3", "window_records", "fallback", "alpha", "beta_raw", "gamma_mos"]


# ------------------------------------------------------------------ the registered fit
def pooled_rolling(train, valid, y_tr, y_va, feats):
    """review_v02_analyses.pooled_rolling, line by line; additionally returns the coefficients per valid row, the
    window size and the fallback flag."""
    comb = pd.concat([train.assign(_y=y_tr, _v=False), valid.assign(_y=y_va, _v=True)], ignore_index=True)
    comb["_pos"] = np.arange(len(comb))
    cs = comb.sort_values("target_time", kind="mergesort").reset_index(drop=True)
    t = timeutil.utc_ns(cs.target_time).astype(np.int64)
    X = np.column_stack([np.ones(len(cs))] + [cs[c].to_numpy(float) for c in feats])
    y = cs._y.to_numpy(float)
    k = X.shape[1]
    cxx = np.concatenate([np.zeros((1, k, k)), np.cumsum(X[:, :, None] * X[:, None, :], 0)])
    cxy = np.concatenate([np.zeros((1, k)), np.cumsum(X * y[:, None], 0)])
    Xtr = np.column_stack([np.ones(len(train))] + [train[c].to_numpy(float) for c in feats])
    fb = np.linalg.solve(Xtr.T @ Xtr + RIDGE * np.eye(k), Xtr.T @ y_tr)
    tv = timeutil.utc_ns(valid.target_time).astype(np.int64)
    ut, inv = np.unique(tv, return_inverse=True)
    up = ut - LAT * 3600 * 10 ** 9
    lo_t = up - WIN * 24 * 3600 * 10 ** 9
    hi = np.searchsorted(t, up, "left"); lo = np.searchsorted(t, lo_t, "left")
    B = np.empty((len(ut), k)); used_fb = np.zeros(len(ut), bool)
    for i in range(len(ut)):
        if hi[i] - lo[i] < OLS_MIN_ROWS:
            B[i] = fb; used_fb[i] = True; continue
        A = cxx[hi[i]] - cxx[lo[i]] + RIDGE * np.eye(k)
        try:
            B[i] = np.linalg.solve(A, cxy[hi[i]] - cxy[lo[i]])
        except np.linalg.LinAlgError:
            B[i] = fb; used_fb[i] = True
    Xv = np.column_stack([np.ones(len(valid))] + [valid[c].to_numpy(float) for c in feats])
    return np.einsum("ij,ij->i", Xv, B[inv]), B[inv], (hi - lo)[inv], used_fb[inv]


# ------------------------------------------------------------------ inputs
utc_times = timeutil.utc_times


def raw_table(d: pd.DataFrame) -> pd.DataFrame:
    """RAW as read (archive extract or stored extract): issue_time as TIME_DTYPE, lead int, raw_mean float."""
    d = d[RAW_COLUMNS].reset_index(drop=True)
    return d.assign(cams_station_id=d["cams_station_id"].astype(str), issue_time=utc_times(d["issue_time"]),
                    lead=d["lead"].astype(int), raw_mean=d["raw_mean"].astype(float))


def mos_rows(slots: pd.DataFrame) -> pd.DataFrame:
    """CAMS-MOS rows (variant == "mos") of slot tables, one value per station, pollutant, slot and valid time.
    Every slot table (the locked one of D and those of D-32 ... D-1) enters through here; target_time is TIME_DTYPE."""
    m = contender._mos(slots)
    m["target_time"] = utc_times(m["target_time"])
    dup = m.duplicated(["cams_station_id", "pollutant", "slot", "target_time"], keep=False)
    if dup.any():
        raise AssertionError(f"{int(dup.sum())} CAMS-MOS rows share a station, pollutant, slot and valid time")
    return m


def raw_extract(archive_parquet) -> pd.DataFrame:
    """Compact RAW of one archive day: cams_station_id, pollutant, issue_time, lead, raw_mean."""
    d = pd.read_parquet(archive_parquet, columns=["station_key", "variable", "issue_time_utc", "lead_hour", "raw40_mean"])
    d = d[d["variable"].isin(RAW_VARIABLES) & d["lead_hour"].isin(list(LEAD_OF_SLOT.values()))].reset_index(drop=True)
    out = raw_table(pd.DataFrame({"cams_station_id": d["station_key"].str.removeprefix("EEA:"), "pollutant": d["variable"],
                                  "issue_time": d["issue_time_utc"], "lead": d["lead_hour"], "raw_mean": d["raw40_mean"]}))
    if out.duplicated(["cams_station_id", "pollutant", "issue_time", "lead"]).any():
        raise AssertionError("archive RAW not unique per station, pollutant, issue and lead")
    return out


def attach_raw(rows: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """RAW of each row's issue time (= valid time - lead of its slot)."""
    r = rows.copy()
    r["lead"] = r["slot"].map(LEAD_OF_SLOT).astype(int)
    r["issue_time"] = utc_times(r["target_time"]) - pd.to_timedelta(r["lead"], unit="h")
    if raw is None or raw.empty:
        r["raw_mean"] = np.nan
        return r
    if raw["issue_time"].dtype != TIME_DTYPE:      # RAW must come through raw_table (raw_extract / raw_day)
        raise TypeError(f"RAW issue_time is {raw['issue_time'].dtype}, expected {TIME_DTYPE}; read it with raw_table")
    n = len(r)
    r = r.merge(raw, on=["cams_station_id", "pollutant", "issue_time", "lead"], how="left")
    assert len(r) == n
    return r


def history_rows(past_slots, obs: pd.DataFrame, station_map: pd.DataFrame, raw: pd.DataFrame) -> pd.DataFrame:
    """Matched (obs, mos, RAW) records: the joins of contender.build_history, keeping the CAMS station for RAW."""
    cols = ["station_id", "cams_station_id", "pollutant", "slot", "target_time", "obs", "mos"]
    past = [p for p in past_slots if p is not None and len(p)]
    if not past or obs.empty:
        return attach_raw(pd.DataFrame(columns=cols), None)
    mos = pd.concat([mos_rows(p) for p in past], ignore_index=True)
    o = obs[["station_id", "pollutant", "target_time", "obs"]].copy()
    o["target_time"] = utc_times(o["target_time"])        # frozen observations and the lock-time tail enter here
    h = o.merge(contender._link(station_map), on=["station_id", "pollutant"]).merge(
        mos, on=["cams_station_id", "pollutant", "target_time"])
    return attach_raw(h[cols], raw)


# ------------------------------------------------------------------ the forecast
def forecast(issue_date: dt.date, today_slots: pd.DataFrame, history: pd.DataFrame, raw_today: pd.DataFrame | None,
             station_map: pd.DataFrame) -> pd.DataFrame:
    tgt = mos_rows(today_slots)
    tgt = attach_raw(tgt.merge(contender._link(station_map), on=["cams_station_id", "pollutant"]), raw_today)
    fit_rows = history.dropna(subset=["raw_mean", "obs", "mos"])
    parts = []
    for (pollutant, slot), t in tgt.groupby(["pollutant", "slot"], sort=True):
        t = t.reset_index(drop=True)
        g = pd.DataFrame({"g": np.nan, "window": 0, "fallback": False, "a": np.nan, "b": np.nan, "c": np.nan}, index=t.index)
        h = fit_rows[(fit_rows["pollutant"] == pollutant) & (fit_rows["slot"] == slot)].reset_index(drop=True)
        ok = t["raw_mean"].notna().to_numpy()
        if ok.any() and len(h):
            v = t[ok].reset_index(drop=True)
            pred, B, n, fbk = pooled_rolling(h, v, (h["obs"] - h["mos"]).to_numpy(float), np.zeros(len(v)), FEATS)
            g.loc[ok, "g"] = v["mos"].to_numpy(float) + pred
            g.loc[ok, "window"], g.loc[ok, "fallback"] = n, fbk
            g.loc[ok, "a"], g.loc[ok, "b"], g.loc[ok, "c"] = B[:, 0], B[:, 1], B[:, 2]
        parts.append(pd.DataFrame({
            "issue_date": str(issue_date), "station_id": t["station_id"], "cams_station_id": t["cams_station_id"],
            "pollutant": pollutant, "slot": slot, "target_time_utc": t["target_time"].dt.strftime("%Y-%m-%dT%H:%MZ"),
            "cams_mos_ugm3": t["mos"], "raw40_ugm3": t["raw_mean"], "raw_available": ok, "g_ugm3": g["g"],
            "window_records": g["window"].astype(int), "fallback": g["fallback"].astype(bool),
            "alpha": g["a"], "beta_raw": g["b"], "gamma_mos": g["c"]}))
    if not parts:
        return pd.DataFrame(columns=COLUMNS)
    out = pd.concat(parts, ignore_index=True)[COLUMNS]
    return out.sort_values(["pollutant", "slot", "station_id"], kind="mergesort").reset_index(drop=True)


def write(df: pd.DataFrame, path) -> None:
    df.to_csv(path, index=False, float_format="%.6f", lineterminator="\n", na_rep="")


# ------------------------------------------------------------------ storage
def archive_client(env=os.environ):
    e = dict(env)
    e["R2_ACCESS_KEY_ID"] = env.get("ARCHIVE_R2_ACCESS_KEY_ID") or env.get("R2_ACCESS_KEY_ID", "")
    e["R2_SECRET_ACCESS_KEY"] = env.get("ARCHIVE_R2_SECRET_ACCESS_KEY") or env.get("R2_SECRET_ACCESS_KEY", "")
    e["R2_BUCKET"] = env.get("ARCHIVE_R2_BUCKET", "aqforecasts-archive")
    return store.client(e), e["R2_BUCKET"]


def archive_keys(day: dt.date) -> tuple[str, str]:
    return (f"archive/cams_europe/{day:%Y/%m}/cams_europe_{day}.parquet",
            f"manifests/cams_europe/{day:%Y/%m}/manifest_cams_europe_{day}.json")


def extract_key(day: dt.date) -> str:
    test = os.environ.get("R2_TEST_PREFIX", "").strip("/")
    return f"{test + '/' if test else ''}shadow_inputs/raw40/raw40_{day}.parquet"


def raw_day(s3, bucket, arch, day: dt.date, work: Path) -> tuple[pd.DataFrame | None, str]:
    """RAW of one issue day: the stored extract, else made from the archive file (SHA-256 checked), else None."""
    work.mkdir(parents=True, exist_ok=True)
    key = extract_key(day)
    path = work / f"raw40_{day}.parquet"
    if store.exists(s3, bucket, key):
        return raw_table(pd.read_parquet(store.get(s3, bucket, key, path))), "extract"
    if arch is None:
        return None, "no archive access"
    a3, abucket = arch
    data_key, man_key = archive_keys(day)
    if not store.exists(a3, abucket, man_key):
        return None, "not in archive"
    man = json.loads(store.get(a3, abucket, man_key, work / f"man_{day}.json").read_text())
    if man.get("schema_version", 0) < 2:
        return None, f"archive schema {man.get('schema_version')}"
    src = store.get(a3, abucket, data_key, work / f"arch_{day}.parquet")
    if hashlib.sha256(src.read_bytes()).hexdigest() != man.get("sha256"):
        src.unlink()
        return None, "archive file does not match its manifest"
    d = raw_extract(src)
    src.unlink()
    d.to_parquet(path, index=False)
    store.put(s3, bucket, key, path)
    return d, "archive"


def locked_files(s3, bucket, day: dt.date, work: Path, dry_run: bool):
    """The lock of day D: its manifest key and SHA-256, the slot table and the lock-time tail."""
    prefix = store.day_prefix("locked", day, dry_run)
    man_key = prefix + f"manifest_{day}.json"
    if not store.exists(s3, bucket, man_key):
        return None
    man_path = store.get(s3, bucket, man_key, work / f"manifest_{day}.json")
    man = json.loads(man_path.read_text())
    if man.get("contender", {}).get("file_role") == "contender_g" and man.get("raw_step", {}).get("status") == "complete":
        return {"manifest_key": man_key, "g_locked": True}
    slots = pd.read_csv(store.get(s3, bucket, prefix + f"cams_slots_{day}.csv", work / f"cams_slots_{day}.csv"),
                        dtype={"station_id": str})
    tail_key = prefix + obs_freeze.tail_name(day)
    tail = obs_freeze.read_table(store.get(s3, bucket, tail_key, work / obs_freeze.tail_name(day))) \
        if store.exists(s3, bucket, tail_key) else pd.DataFrame(columns=obs_freeze.COLUMNS)
    return {"manifest_key": man_key, "manifest_sha256": hashlib.sha256(man_path.read_bytes()).hexdigest(),
            "slots": slots, "tail": tail, "tail_stored": len(tail) > 0, "g_locked": False}


def run_day(s3, bucket, arch, day: dt.date, work: Path, dry_run: bool, now: dt.datetime) -> dict:
    prefix = store.day_prefix("shadow", day, dry_run)
    man_name = f"manifest_shadow_g_{day}.json"
    if store.exists(s3, bucket, prefix + man_name):
        return {"issue_date": str(day), "status": "already done"}
    lock = locked_files(s3, bucket, day, work / "lock", dry_run)
    if lock is None:
        return {"issue_date": str(day), "status": "no lock"}
    if lock.get("g_locked"):            # PR30 (G) was locked with the day: no shadow needed, nothing written
        return {"issue_date": str(day), "status": "G locked with the day"}
    raw_today, src_today = raw_day(s3, bucket, arch, day, work / "raw")
    wait_until = dt.datetime.combine(day + dt.timedelta(days=1), dt.time(0), tzinfo=dt.timezone.utc) + dt.timedelta(hours=RAW_WAIT_HOURS)
    if raw_today is None and now < wait_until:
        return {"issue_date": str(day), "status": "pending", "raw": src_today, "wait_until_utc": wait_until.isoformat()}
    station_map = capture_eea.load_station_map()
    raw_hist, hist_src = [], {}
    if raw_today is not None:
        for d in contender.history_days(day):
            r, s = raw_day(s3, bucket, arch, d, work / "raw")
            hist_src[str(d)] = s
            if r is not None:
                raw_hist.append(r)
    from .lock_day import load_past_slots
    past, found, missing = load_past_slots(s3, bucket, day, work / "hist", dry_run)
    frozen, input_files, missing_obs, unreadable = obs_freeze.load_window(s3, bucket, day, work / "obs", dry_run)
    obs = pd.concat([frozen, lock["tail"]], ignore_index=True) if len(lock["tail"]) else frozen
    raw_all = pd.concat(raw_hist, ignore_index=True) if raw_hist else None
    hist = history_rows(past, obs, station_map, raw_all)
    fc = forecast(day, lock["slots"], hist, raw_today, station_map)
    status = "computed" if raw_today is not None else "raw_missing"
    out = work / "out"; out.mkdir(parents=True, exist_ok=True)
    files = {"shadow_g": out / f"shadow_g_{day}.csv"}
    write(fc, files["shadow_g"])
    man = locking.build_manifest(str(day), files)
    man.update({
        "series": "G (unpublished shadow): pooled OLS of (obs - MOS) on {1, RAW, MOS}, 30-day window, 48 h latency",
        "status": status, "computed_utc": now.isoformat(timespec="seconds"),
        "note": "computed after the lock from archived RAW; not a locked forecast; not scored or published",
        "lock": {"manifest_key": lock["manifest_key"], "manifest_sha256": lock["manifest_sha256"], "tail_stored": lock["tail_stored"]},
        "raw": {"issue_day": src_today, "history_days": hist_src,
                "history_days_without_raw": sorted(k for k, v in hist_src.items() if v not in ("extract", "archive"))},
        "history": {"slot_days_found": len(found), "slot_days_missing": missing, "frozen_obs_days": len(input_files),
                    "frozen_obs_days_missing": missing_obs, "frozen_obs_days_unreadable": unreadable,
                    "records": int(len(hist)), "records_with_raw": int(hist["raw_mean"].notna().sum())},
        "forecasts": {"rows": int(len(fc)), "with_raw": int(fc["raw_available"].sum()) if len(fc) else 0,
                      "issued": int(fc["g_ugm3"].notna().sum()) if len(fc) else 0,
                      "fallback": int(fc["fallback"].sum()) if len(fc) else 0},
    })
    (out / man_name).write_bytes(locking.manifest_bytes(man))
    store.put_day(s3, bucket, "shadow", day, [files["shadow_g"], out / man_name], dry_run)
    return {"issue_date": str(day), "status": status, **man["forecasts"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--date", help="one issue day YYYY-MM-DD")
    g.add_argument("--catch-up", action="store_true", help="every locked day since --since without a shadow record")
    ap.add_argument("--since", default=str(DEFAULT_SINCE))
    ap.add_argument("--out", default="shadow_out")
    ap.add_argument("--dry-run", action="store_true", help="read dryrun/locked, store under dryrun/shadow")
    a = ap.parse_args(argv)
    now = dt.datetime.now(dt.timezone.utc)
    s3, bucket = store.client(), os.environ["R2_BUCKET"]
    try:
        arch = archive_client()
    except Exception as exc:            # no archive access: days stay pending, then are recorded as raw_missing
        print(json.dumps({"archive": "unavailable", "error": str(exc)[:200]}))
        arch = None
    days = [dt.date.fromisoformat(a.date)] if a.date else \
        [dt.date.fromisoformat(a.since) + dt.timedelta(days=k) for k in range((now.date() - dt.date.fromisoformat(a.since)).days + 1)]
    report = []
    for day in days:
        try:
            r = run_day(s3, bucket, arch, day, Path(a.out) / str(day), a.dry_run, now)
        except Exception as exc:       # one bad day must not stop the others
            r = {"issue_date": str(day), "status": "failed", "error": str(exc)[:300]}
        report.append(r)
        print(json.dumps(r), flush=True)
    return 1 if any(r["status"] == "failed" for r in report) else 0


if __name__ == "__main__":
    sys.exit(main())
