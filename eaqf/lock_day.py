"""Lock one issue day.

Steps: capture the CAMS station forecasts; read the benchmark forecasts of the
previous 32 issue days from the bucket; retrieve observations; compute the
contender (30d-RBC); write one manifest over all files; store everything
write-once in the bucket.

Deadline: 14:00 UTC on the issue day.  A real run after the deadline refuses
to lock (exit 4); a dry run locks anyway and marks the manifest "late".  The
scoring step does not score a lock whose manifest the bucket received after
the deadline.

CAMS publishes the forecast in stages (20 Nov 2026: days 0-1 at 07:38 UTC, all
four days by 08:08 UTC on 21 Nov).  A day is locked only when the archive
reaches lead 95; before 13:07 UTC an archive that falls short is not locked
(status "incomplete", exit 0, nothing stored) and the next cron retries.  From
13:07 UTC on, whatever exists is locked with "partial": true and the scored
slots without any row listed in "missing_slots"; those slots are not scored.

Contender (protocol v1, --raw-step, repository variable LOCK_RAW_STEP=true): PR30, the pooled recalibration G.
The lock requests the issue day's gridded CAMS ensemble (eaqf.capture_raw; no request after 13:30 UTC), locks
raw40_<D>.csv.gz and contender_g_<D>.csv, and records the grid file's SHA-256 and the history RAW files used
(the history days' own locked raw40 files, else the shadow extracts or the archive).  RAW is part of completeness:
before 13:07 UTC a day without RAW for all four pollutants and leads is not locked ("incomplete", the next run
retries); from 13:07 UTC the day is locked with whatever RAW exists, marked partial, and the pollutant/slot cells
without RAW have no PR30 forecast.  A sampling point without RAW gets no PR30 forecast for that slot.  Nothing is
imputed.  30d-RBC is still computed and locked as a secondary series; it is not scored.

Exit codes: 0 locked now, already locked, or incomplete (not locked yet); 3
forecast not yet available (nothing published); 4 deadline passed; other
values are errors.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

import pandas as pd

from . import capture_cams, capture_eea, contender, locking, obs_freeze, store

MIN_SCORED_ROWS = 1
MIN_LEAD_HOUR_MAX = 95      # the full 96-hour archive; the whole archive is hashed and stored as the benchmark record
PARTIAL_FROM_UTC = dt.time(13, 7)   # last cron hour: from here on lock whatever exists, so the 14:00 deadline is met
SCORED_SLOTS = tuple(sorted(capture_cams.SLOT_OF_LEAD.values()))
DEADLINE_HOUR_UTC = 14      # protocol: a day not locked by 14:00 UTC on its issue day is missed


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def partial_from(day: dt.date) -> dt.datetime:
    return dt.datetime.combine(day, PARTIAL_FROM_UTC, tzinfo=dt.timezone.utc)


def deadline(day: dt.date) -> dt.datetime:
    return dt.datetime.combine(day, dt.time(DEADLINE_HOUR_UTC), tzinfo=dt.timezone.utc)


def mos_coverage(slots: pd.DataFrame) -> dict:
    """Share of station rows with a CAMS-MOS value, by pollutant and slot."""
    m = slots[slots["variant"] == "mos"]
    g = m.groupby(["pollutant", "slot"])["value_ugm3"]
    have, total = g.count(), g.size()
    return {f"{p}_{s}": {"stations": int(total[(p, s)]), "with_value": int(have[(p, s)])} for p, s in total.index}


RAW_STEP_LATEST_UTC = dt.time(13, 30)   # no grid request starts later, so the 14:00 deadline holds
# The contender of protocol v1 when the RAW step is on (--raw-step, repository variable LOCK_RAW_STEP).
CONTENDER_G = {"name": "PR30", "file_role": "contender_g", "value_column": "g_ugm3",
               "definition": "pooled recalibration: per pollutant and slot, OLS of (obs - CAMS-MOS) on {1, RAW, CAMS-MOS} "
                             "over [t - 30 d - 48 h, t - 48 h), ridge 1e-6, fallback below 200 records; "
                             "G of the registered protocols OSF 2ehj9 and zce98",
               "secondary_unscored": ["contender_30d_rbc"]}


def raw_today(day: dt.date, out: Path, now: dt.datetime):
    """RAW of issue day D from the ADS grid (eaqf.capture_raw). Returns (table or None, info); info["status"] is
    "complete" (all 4 pollutants x 4 leads), "incomplete" (some pollutant/lead without any row), "failed" or "skipped"
    (no request after RAW_STEP_LATEST_UTC)."""
    from . import capture_raw
    if now.time() >= RAW_STEP_LATEST_UTC:
        return None, {"status": "skipped", "reason": f"no grid request after {RAW_STEP_LATEST_UTC} UTC"}
    t0 = _now()
    try:
        table, info = capture_raw.capture(day, out / "raw")
    except Exception as exc:
        return None, {"status": "failed", "error": str(exc)[:300], "seconds": round((_now() - t0).total_seconds(), 1)}
    return table, {"status": "complete" if not info["missing_cells"] else "incomplete", **info}


def raw_history(s3, bucket, day: dt.date, work: Path, dry_run: bool):
    """RAW of the history issue days D-32 ... D-1: the day's own locked raw40 file, else the shadow series' extract,
    else the archive (SHA-256 checked against its manifest). Returns (RAW table or None, file entries, days without)."""
    from . import capture_raw, shadow_g
    try:
        arch = shadow_g.archive_client()
    except Exception:
        arch = None
    frames, entries, without = [], [], []
    for d in contender.history_days(day):
        name = f"raw40_{d}.csv.gz"
        keys = [store.day_prefix("locked", d, dry_run) + name] + ([store.day_prefix("locked", d) + name] if dry_run else [])
        key, path = store.get_first(s3, bucket, keys, work / "locked" / name)
        if key is not None:
            frames.append(shadow_g.raw_table(capture_raw.read_raw40(path)))
            entries.append({"day": str(d), "source": "locked", "key": key, "sha256": locking.sha256_file(path)})
            continue
        r, how = shadow_g.raw_day(s3, bucket, arch, d, work / "extracts")
        if r is None:
            without.append(str(d))
            continue
        frames.append(r)
        entries.append({"day": str(d), "source": how, "key": shadow_g.extract_key(d),
                        "sha256": locking.sha256_file(work / "extracts" / f"raw40_{d}.parquet")})
    return (pd.concat(frames, ignore_index=True) if frames else None), entries, without


def g_summary(fc: pd.DataFrame) -> dict:
    cells = fc.groupby(["pollutant", "slot"])["g_ugm3"].agg(lambda v: int(v.notna().sum()))
    return {"rows": int(len(fc)), "issued": int(fc["g_ugm3"].notna().sum()),
            "without_raw": int((~fc["raw_available"].astype(bool)).sum()), "fallback": int(fc["fallback"].sum()),
            "cells_without_forecast": sorted(f"{p}/{s}" for (p, s), n in cells.items() if n == 0)}


def load_past_slots(s3, bucket, day: dt.date, work: Path, dry_run: bool):
    """Slot tables of the history days; locked ones first, then backfilled ones."""
    tables, found, missing = [], {}, []
    for d in contender.history_days(day):
        name = f"cams_slots_{d}.csv"
        keys = [store.day_prefix("locked", d, dry_run) + name, store.day_prefix("backfill", d) + name]
        if dry_run:
            keys.insert(1, store.day_prefix("locked", d) + name)
        key, path = store.get_first(s3, bucket, keys, work / "history" / name)
        if key is None:
            missing.append(str(d))
            continue
        found[str(d)] = key.split("/")[0] if not key.startswith("dryrun/") else "dryrun"
        tables.append(pd.read_csv(path, dtype={"station_id": str}))
    return tables, found, missing


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--date", help="issue date YYYY-MM-DD (default: today, UTC)")
    ap.add_argument("--out", default="lock_out")
    ap.add_argument("--countries", help="CAMS countries, comma-separated subset, for tests")
    ap.add_argument("--eea-countries", help="EEA ISO codes, comma-separated subset, for tests")
    ap.add_argument("--dry-run", action="store_true", help="store under dryrun/")
    ap.add_argument("--no-store", action="store_true", help="capture only; no bucket, no contender")
    ap.add_argument("--raw-step", action="store_true",
                    help="protocol v1: request today's RAW grid and lock PR30 (G) as the contender (contender_g_<day>.csv)")
    ap.add_argument("--freeze-dir", default="freeze_out",
                    help="where the freeze step of this job left the lock-time tail (else the lock downloads it)")
    a = ap.parse_args(argv)
    now = _now()
    day = dt.date.fromisoformat(a.date) if a.date else now.date()
    out = Path(a.out)
    manifest_name = f"manifest_{day}.json"

    late = now > deadline(day)
    if late and not a.dry_run and not a.no_store:
        print(json.dumps({"issue_date": str(day), "status": "deadline passed",
                          "deadline_utc": deadline(day).isoformat(timespec="minutes"),
                          "now_utc": now.isoformat(timespec="minutes")}))
        return 4

    s3 = bucket = None
    if not a.no_store:
        s3, bucket = store.client(), os.environ["R2_BUCKET"]
        if store.exists(s3, bucket, store.day_prefix("locked", day, a.dry_run) + manifest_name):
            print(json.dumps({"issue_date": str(day), "status": "already locked"}))
            return 0

    countries = [c.strip() for c in a.countries.split(",")] if a.countries else None
    try:
        result = capture_cams.capture(day, out, countries, gzip_table=True)
    except Exception as exc:  # most often: today's run is not published yet
        print(json.dumps({"issue_date": str(day), "status": "not available", "error": str(exc)[:500]}))
        return 3
    if result["summary"]["rows_in_scored_slots"] < MIN_SCORED_ROWS:
        print(json.dumps({"issue_date": str(day), "status": "not available", "error": "no rows in scored slots"}))
        (out / manifest_name).unlink(missing_ok=True)      # capture's own manifest is not a lock
        return 3
    summary = result["summary"]
    missing_slots = [s for s in SCORED_SLOTS if s not in summary["slots_present"]]
    partial = summary["lead_time_hour_max"] < MIN_LEAD_HOUR_MAX
    if partial and now < partial_from(day):
        print(json.dumps({"issue_date": str(day), "status": "incomplete",
                          "lead_time_hour_max": summary["lead_time_hour_max"], "missing_slots": missing_slots,
                          "partial_from_utc": partial_from(day).isoformat(timespec="minutes")}))
        (out / manifest_name).unlink(missing_ok=True)      # else the workflow would timestamp it as the lock
        return 0
    raw_t, raw_info = (None, None)
    if a.raw_step and s3 is not None:
        # PR30 needs RAW of D: before 13:07 UTC a day without complete RAW is not locked and the next run retries
        raw_t, raw_info = raw_today(day, out, _now())
        if raw_info["status"] != "complete" and _now() < partial_from(day):
            print(json.dumps({"issue_date": str(day), "status": "incomplete", "reason": "RAW of the issue day",
                              "raw_step": raw_info, "partial_from_utc": partial_from(day).isoformat(timespec="minutes")}))
            (out / manifest_name).unlink(missing_ok=True)
            return 0
    report = {"issue_date": str(day), "status": "captured", "started_utc": now.isoformat(timespec="seconds"),
              "deadline_utc": deadline(day).isoformat(timespec="minutes"), "late": late,
              "partial": partial, "missing_slots": missing_slots, "cams": summary}
    if s3 is None:
        print(json.dumps(report, indent=2))
        return 0

    files = {"cams_archive": out / f"cams_{day}.zip", "cams_table": out / f"cams_{day}.csv.gz"}
    cams = pd.read_csv(files["cams_table"], dtype={"station_id": str})
    if set(cams["run_date"].astype(str)) != {str(day)}:
        print(json.dumps({"issue_date": str(day), "status": "not available",
                          "error": "archive holds another run date: " + ",".join(sorted(set(cams["run_date"].astype(str)))[:3])}))
        (out / manifest_name).unlink(missing_ok=True)
        return 3
    today_slots = contender.slot_table(cams)
    files["cams_slots"] = out / f"cams_slots_{day}.csv"
    report["mos_coverage"] = mos_coverage(today_slots)
    capture_cams.write_canonical(today_slots, files["cams_slots"])
    del cams

    past, found, missing = load_past_slots(s3, bucket, day, out, a.dry_run)
    report["history"] = {"days_found": len(found), "days_missing": missing,
                         "sources": {k: list(found.values()).count(k) for k in sorted(set(found.values()))}}

    # Contender window: the frozen daily observation files (D-33 ... D-3, written by the freeze step)
    # plus the lock-time tail (D-2 00:00, D-2 16:00 and D-1 00:00).  No EEA download of its own, except the
    # tail when the freeze step of this job did not leave one.
    eea_cc = [c.strip().upper() for c in a.eea_countries.split(",")] if a.eea_countries else None
    station_map = capture_eea.load_station_map()
    frozen, input_files, missing_days, unreadable_days = obs_freeze.load_window(s3, bucket, day, out, a.dry_run)
    try:
        tail_path, tail_info = obs_freeze.tail_for_lock(day, a.freeze_dir, out, now, eea_cc)
        tail = obs_freeze.read_table(tail_path)
    except Exception as exc:      # the lock goes ahead without the tail; the manifest says so
        tail_path, tail_info, tail = None, {"error": str(exc)[:300]}, pd.DataFrame(columns=obs_freeze.COLUMNS)
    obs = pd.concat([frozen, tail], ignore_index=True)
    if tail_path is not None:
        files["contender_tail_observations"] = out / obs_freeze.tail_name(day)
        if Path(tail_path) != files["contender_tail_observations"]:
            files["contender_tail_observations"].write_bytes(Path(tail_path).read_bytes())
    report["observations"] = {
        "rows": int(len(obs)), "sampling_points": int(obs["station_id"].nunique()) if len(obs) else 0,
        "frozen_days_used": len(input_files), "frozen_days_missing": missing_days,
        "frozen_days_unreadable": unreadable_days,
        "tail": {k: tail_info[k] for k in tail_info if k in ("rows", "source", "retrieved_utc", "download_seconds", "errors", "error")},
    }

    history = contender.build_history(past, obs, station_map)
    fc = contender.forecast(day, today_slots, history, station_map)
    files["contender_30d_rbc"] = out / f"contender_30d_rbc_{day}.csv"
    contender.write(fc, files["contender_30d_rbc"])
    report["contender"] = {
        "rows": int(len(fc)), "forecasts_issued": int(fc["contender_ugm3"].notna().sum()),
        "history_records": int(len(history)),
        "share_without_forecast": round(float(fc["contender_ugm3"].isna().mean()), 4) if len(fc) else None,
        "median_records_in_window": float(fc["n_window"].median()) if len(fc) else None,
        "by_pollutant": {p: {"rows": int(len(g)), "without_forecast": int(g["contender_ugm3"].isna().sum()),
                             "mean_abs_correction": round(float(g["correction_ugm3"].abs().mean()), 3)}
                         for p, g in fc.groupby("pollutant")},
    }

    if a.raw_step:
        from . import shadow_g
        if raw_t is not None:
            files["raw40"] = out / "raw" / raw_info["file"]
        hist_raw, raw_entries, raw_without = raw_history(s3, bucket, day, out / "raw_history", a.dry_run)
        g_hist = shadow_g.history_rows(past, obs, station_map, hist_raw)
        g_fc = shadow_g.forecast(day, today_slots, g_hist, shadow_g.raw_table(raw_t) if raw_t is not None and len(raw_t) else None,
                                 station_map)
        files["contender_g"] = out / f"contender_g_{day}.csv"
        shadow_g.write(g_fc, files["contender_g"])
        report["raw_step"] = raw_info
        report["contender_g"] = g_summary(g_fc) | {"history_records": int(len(g_hist)),
                                                   "history_records_with_raw": int(g_hist["raw_mean"].notna().sum()),
                                                   "history_days_without_raw": raw_without}

    manifest = locking.build_manifest(str(day), files)
    manifest["locked_utc"] = _now().isoformat(timespec="seconds")
    manifest["deadline_utc"] = deadline(day).isoformat(timespec="minutes")
    manifest["late"] = _now() > deadline(day)
    manifest["partial"] = partial or bool(a.raw_step and raw_info["status"] != "complete")
    manifest["missing_slots"] = missing_slots
    manifest["input_files"] = input_files      # frozen daily observation files read for the contender window
    if a.raw_step:
        manifest["contender"] = CONTENDER_G
        manifest["raw_step"] = raw_info
        manifest["raw_history"] = {"files": raw_entries, "days_without_raw": raw_without}
        manifest["contender_g"] = report["contender_g"]
    manifest["contender_input"] = {"window_days": obs_freeze.WINDOW_DAYS, "frozen_days_used": len(input_files),
                                   "frozen_days_missing": missing_days, "frozen_days_unreadable": unreadable_days,
                                   "tail": tail_info if tail_path is not None else {"error": tail_info.get("error")}}
    (out / manifest_name).write_bytes(locking.manifest_bytes(manifest))
    report["manifest"] = manifest
    report["partial"] = manifest["partial"]
    report["stored"] = store.put_day(s3, bucket, "locked", day, list(files.values()) + [out / manifest_name], a.dry_run)
    report["status"] = "locked"
    report["finished_utc"] = _now().isoformat(timespec="seconds")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
