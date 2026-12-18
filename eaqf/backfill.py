"""Retrieve CAMS station forecasts for past issue days, as history for the contender.

Backfilled files were not locked on their issue day and are never scored; they
only supply the benchmark values inside the contender's 30-day windows.  They
are stored under backfill/YYYY/MM/DD/ (archive and slot table).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

import pandas as pd

from . import capture_cams, contender, store


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--from", dest="first", required=True, help="first issue date YYYY-MM-DD")
    ap.add_argument("--to", dest="last", required=True, help="last issue date YYYY-MM-DD")
    ap.add_argument("--out", default="backfill_out")
    ap.add_argument("--countries", help="comma-separated subset, for tests")
    a = ap.parse_args(argv)
    first, last = dt.date.fromisoformat(a.first), dt.date.fromisoformat(a.last)
    if last >= dt.datetime.now(dt.timezone.utc).date():
        raise SystemExit("backfill is for past issue days only")
    s3, bucket = store.client(), os.environ["R2_BUCKET"]
    countries = [c.strip() for c in a.countries.split(",")] if a.countries else None
    report, failed = {}, 0
    day = first
    while day <= last:
        prefix = store.day_prefix("backfill", day)
        slots_name = f"cams_slots_{day}.csv"
        if store.exists(s3, bucket, prefix + slots_name):
            report[str(day)] = "exists"
        else:
            try:
                out = Path(a.out) / str(day)
                res = capture_cams.capture(day, out, countries)
                cams = pd.read_csv(out / f"cams_{day}.csv", dtype={"station_id": str})
                capture_cams.write_canonical(contender.slot_table(cams), out / slots_name)
                store.put(s3, bucket, prefix + f"cams_{day}.zip", out / f"cams_{day}.zip")
                store.put(s3, bucket, prefix + slots_name, out / slots_name)   # last: marks the day complete
                report[str(day)] = {"rows_in_scored_slots": res["summary"]["rows_in_scored_slots"],
                                    "stations": res["summary"]["stations"]}
                for f in out.iterdir():
                    f.unlink()
            except Exception as exc:
                failed += 1
                report[str(day)] = {"error": str(exc)[:300]}
        print(f"{day}: {report[str(day)]}", flush=True)
        day += dt.timedelta(days=1)
    print(json.dumps({"days": len(report), "failed": failed, "report": report}, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
