"""Does CAMS change the station forecasts of an issue day after the fact?

For each issue day: retrieve the day again now, and compare with every copy
already stored (dry-run lock, backfill, real lock).  Per cell (pollutant and
slot, CAMS-MOS rows) it reports how many station rows had a value in each copy,
how many values appeared since the stored copy, how many disappeared, and how
many changed.  The fresh copy is kept under diagnostics/ for the record.
Read-only towards locked and backfilled files.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import capture_cams, contender, store

KEY = ["station_id", "pollutant", "variant", "slot"]
TOL = 1e-6


def compare(old: pd.DataFrame, new: pd.DataFrame) -> dict:
    """Cell-level comparison of two slot tables (CAMS-MOS rows only)."""
    o = old[old["variant"] == "mos"][KEY + ["value_ugm3"]].drop_duplicates(KEY)
    n = new[new["variant"] == "mos"][KEY + ["value_ugm3"]].drop_duplicates(KEY)
    j = o.merge(n, on=KEY, how="outer", suffixes=("_old", "_new"))
    out = {}
    for (p, s), g in j.groupby(["pollutant", "slot"]):
        a, b = g["value_ugm3_old"], g["value_ugm3_new"]
        both = a.notna() & b.notna()
        out[f"{p}_{s}"] = {
            "rows": int(len(g)),
            "with_value_stored": int(a.notna().sum()),
            "with_value_now": int(b.notna().sum()),
            "appeared": int((a.isna() & b.notna()).sum()),
            "disappeared": int((a.notna() & b.isna()).sum()),
            "changed": int((both & ((a - b).abs() > TOL)).sum()),
            "max_abs_change": round(float((a - b)[both].abs().max()), 4) if both.any() else None,
        }
    return out


def total(cells: dict) -> dict:
    keys = ["rows", "with_value_stored", "with_value_now", "appeared", "disappeared", "changed"]
    return {k: int(sum(c[k] for c in cells.values())) for k in keys}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--from", dest="first", required=True)
    ap.add_argument("--to", dest="last", required=True)
    ap.add_argument("--out", default="revision_out")
    a = ap.parse_args(argv)
    s3, bucket = store.client(), os.environ["R2_BUCKET"]
    now = dt.datetime.now(dt.timezone.utc)
    day, last, report = dt.date.fromisoformat(a.first), dt.date.fromisoformat(a.last), {}
    while day <= last:
        out = Path(a.out) / str(day)
        entry = {}
        try:
            capture_cams.capture(day, out)
            fresh = contender.slot_table(pd.read_csv(out / f"cams_{day}.csv", dtype={"station_id": str}))
            fresh_path = out / f"cams_slots_{day}.csv"
            capture_cams.write_canonical(fresh, fresh_path)
            store.put(s3, bucket, f"diagnostics/revisions/{now:%Y%m%dT%H%M}/cams_slots_{day}.csv", fresh_path)
            entry["retrieved_utc"] = now.isoformat(timespec="minutes")
        except Exception as exc:
            report[str(day)] = {"error": str(exc)[:300]}
            print(f"{day}: error", flush=True)
            day += dt.timedelta(days=1)
            continue
        name = f"cams_slots_{day}.csv"
        for label, key in [("dryrun_lock", store.day_prefix("locked", day, True) + name),
                           ("backfill", store.day_prefix("backfill", day) + name),
                           ("lock", store.day_prefix("locked", day) + name)]:
            if not store.exists(s3, bucket, key):
                continue
            stored_at = store.last_modified(s3, bucket, key)
            old = pd.read_csv(store.get(s3, bucket, key, out / f"{label}_{name}"), dtype={"station_id": str})
            cells = compare(old, fresh)
            entry[label] = {"stored_utc": stored_at.isoformat(timespec="minutes") if stored_at else None,
                            "total": total(cells), "cells": cells}
        report[str(day)] = entry
        print(f"{day}: " + json.dumps({k: v["total"] if isinstance(v, dict) and "total" in v else v
                                        for k, v in entry.items()}), flush=True)
        day += dt.timedelta(days=1)
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
