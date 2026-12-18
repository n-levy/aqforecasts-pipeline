"""Print, for stored issue days, where the slot table is and how many station
rows have a CAMS-MOS value, by pollutant and slot.  Read-only."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

import pandas as pd

from . import lock_day, store


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--from", dest="first", required=True)
    ap.add_argument("--to", dest="last", required=True)
    ap.add_argument("--out", default="inspect_out")
    a = ap.parse_args(argv)
    s3, bucket = store.client(), os.environ["R2_BUCKET"]
    day, last, report = dt.date.fromisoformat(a.first), dt.date.fromisoformat(a.last), {}
    while day <= last:
        name = f"cams_slots_{day}.csv"
        keys = [store.day_prefix("locked", day) + name, store.day_prefix("locked", day, True) + name,
                store.day_prefix("backfill", day) + name]
        key, path = store.get_first(s3, bucket, keys, Path(a.out) / name)
        if key is None:
            report[str(day)] = None
        else:
            cov = lock_day.mos_coverage(pd.read_csv(path, dtype={"station_id": str}))
            report[str(day)] = {"source": key.rsplit("/", 4)[0],
                                "mos_share_with_value": {k: round(v["with_value"] / v["stations"], 3) if v["stations"] else None
                                                         for k, v in cov.items()},
                                "mos_stations": {k: v["stations"] for k, v in cov.items()}}
            manifest_key = store.day_prefix("locked", day, True) + f"manifest_{day}.json"
            t = store.last_modified(s3, bucket, manifest_key)
            if t is not None:
                report[str(day)]["dryrun_manifest_written_utc"] = t.isoformat(timespec="minutes")
        day += dt.timedelta(days=1)
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
