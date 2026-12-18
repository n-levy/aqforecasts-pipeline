"""Why do recent issue days have fewer CAMS-MOS values?  Read-only diagnostics.

1. For each issue day: share of CAMS-MOS station rows with a value, by country
   and pollutant (all four slots together).
2. Between a reference day and a target day: the stations (CAMS identifier and
   pollutant) that had a CAMS-MOS value on the reference day, split into those
   that kept it and those that lost it on the target day; for each group, the
   share that had EEA observations in the three days before the target day
   (from the observations stored with the target day's lock, hours 00 and 16
   UTC).  If the stations that lost CAMS-MOS still had observations at the EEA,
   the gap is on the CAMS side; if they had none, an observation gap explains it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

import pandas as pd

from . import obs_freeze, store

DAYS_BEFORE = 3


def _slots(s3, bucket, day: dt.date, work: Path):
    name = f"cams_slots_{day}.csv"
    keys = [store.day_prefix("locked", day) + name, store.day_prefix("locked", day, True) + name,
            store.day_prefix("backfill", day) + name]
    key, path = store.get_first(s3, bucket, keys, work / name)
    return None if key is None else pd.read_csv(path, dtype={"station_id": str})


def mos_by_country(slots: pd.DataFrame) -> dict:
    m = slots[slots["variant"] == "mos"]
    g = m.groupby(["country", "pollutant"])["value_ugm3"]
    share = (g.count() / g.size()).round(3)
    out = {}
    for (c, p), v in share.items():
        out.setdefault(c, {})[p] = float(v)
    return out


def station_has_mos(slots: pd.DataFrame) -> pd.DataFrame:
    """One row per CAMS station and pollutant: True if any slot has a CAMS-MOS value."""
    m = slots[slots["variant"] == "mos"]
    h = m.groupby(["station_id", "country", "pollutant"])["value_ugm3"].apply(lambda s: s.notna().any())
    return h.rename("has_mos").reset_index().rename(columns={"station_id": "cams_station_id"})


def transitions(ref: pd.DataFrame, tgt: pd.DataFrame, obs: pd.DataFrame, target_day: dt.date) -> dict:
    a = station_has_mos(ref)
    b = station_has_mos(tgt)
    j = a[a["has_mos"]].merge(b, on=["cams_station_id", "country", "pollutant"], how="left", suffixes=("_ref", "_tgt"))
    j["has_mos_tgt"] = j["has_mos_tgt"].fillna(False).astype(bool)
    o = obs.copy()
    o["target_time"] = pd.to_datetime(o["target_time"], utc=True)
    start = pd.Timestamp(target_day - dt.timedelta(days=DAYS_BEFORE), tz="UTC")
    end = pd.Timestamp(target_day, tz="UTC")
    recent = o[(o["target_time"] >= start) & (o["target_time"] < end)]
    n_obs = recent.groupby(["cams_station_id", "pollutant"]).size().rename("n_obs").reset_index()
    n_obs["pollutant"] = n_obs["pollutant"].str.upper()
    j = j.merge(n_obs, on=["cams_station_id", "pollutant"], how="left")
    j["n_obs"] = j["n_obs"].fillna(0).astype(int)
    expected = 2 * DAYS_BEFORE
    out = {"expected_obs_per_station": expected, "by_pollutant": {}, "lost_by_country": {}}
    for p, g in j.groupby("pollutant"):
        kept, lost = g[g["has_mos_tgt"]], g[~g["has_mos_tgt"]]
        out["by_pollutant"][p] = {
            "had_mos_on_reference_day": int(len(g)), "kept": int(len(kept)), "lost": int(len(lost)),
            "kept_share_with_any_obs": round(float((kept["n_obs"] > 0).mean()), 3) if len(kept) else None,
            "lost_share_with_any_obs": round(float((lost["n_obs"] > 0).mean()), 3) if len(lost) else None,
            "kept_mean_obs": round(float(kept["n_obs"].mean()), 2) if len(kept) else None,
            "lost_mean_obs": round(float(lost["n_obs"].mean()), 2) if len(lost) else None,
        }
    lost = j[~j["has_mos_tgt"]]
    for c, g in lost.groupby("country"):
        out["lost_by_country"][c] = {"lost": int(len(g)), "of": int((j["country"] == c).sum()),
                                     "share_with_any_obs": round(float((g["n_obs"] > 0).mean()), 3)}
    out["lost_by_country"] = dict(sorted(out["lost_by_country"].items(), key=lambda kv: -kv[1]["lost"]))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--from", dest="first", required=True)
    ap.add_argument("--to", dest="last", required=True)
    ap.add_argument("--reference", required=True, help="issue day with normal coverage")
    ap.add_argument("--target", required=True, help="issue day with low coverage; needs a stored lock with observations")
    ap.add_argument("--out", default="coverage_out")
    a = ap.parse_args(argv)
    s3, bucket = store.client(), os.environ["R2_BUCKET"]
    work = Path(a.out)
    report = {"mos_share_by_country": {}}
    day, last = dt.date.fromisoformat(a.first), dt.date.fromisoformat(a.last)
    while day <= last:
        sl = _slots(s3, bucket, day, work)
        report["mos_share_by_country"][str(day)] = None if sl is None else mos_by_country(sl)
        day += dt.timedelta(days=1)
    ref_day, tgt_day = dt.date.fromisoformat(a.reference), dt.date.fromisoformat(a.target)
    ref, tgt = _slots(s3, bucket, ref_day, work), _slots(s3, bucket, tgt_day, work)
    name = f"observations_used_{tgt_day}.csv"
    key, path = store.get_first(s3, bucket, [store.day_prefix("locked", tgt_day) + name,
                                             store.day_prefix("locked", tgt_day, True) + name], work / name)
    if key is None:      # days locked since 22 Nov 2026 have no observations_used file: use the frozen day
        got = obs_freeze.read_frozen_day(s3, bucket, tgt_day, work, True) or obs_freeze.read_frozen_day(s3, bucket, tgt_day, work, False)
        if got is not None:
            key, path = got[2], work / "frozen" / obs_freeze.data_name(tgt_day)
    if ref is None or tgt is None or key is None:
        report["transitions"] = {"error": "reference or target slot table, or target observations, not found"}
    else:
        obs = pd.read_csv(path, dtype={"station_id": str, "cams_station_id": str})
        report["transitions"] = {"reference": str(ref_day), "target": str(tgt_day),
                                 **transitions(ref, tgt, obs, tgt_day)}
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
