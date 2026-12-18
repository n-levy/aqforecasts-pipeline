"""Release locked forecast files to the public bucket after their last target time.

Protocol §5: forecast files are released once their last target time has passed.
The full CAMS table runs to lead hour 95 from 00 UTC of issue day D, so the
last target time is D+3 23:00 UTC and a day is released from D+4 00:00 UTC.

Released (copied unchanged, so their SHA-256 still matches the manifest):
  cams_<D>.zip, cams_<D>.csv.gz (or .csv on old days), cams_slots_<D>.csv,
  contender_30d_rbc_<D>.csv, contender_g_<D>.csv (PR30) and raw40_<D>.csv.gz (its RAW input, derived from
  CAMS data), manifest_<D>.json and its .ots proofs.
Never released: the observation tail and any other observation file (EEA terms),
and nothing outside locked/ (Nir, 23 Nov 2026: forecasts are published, the
other collected data are not).

Target: the bucket in R2_PUBLIC_BUCKET, keys forecasts/YYYY/MM/DD/<file>
(dry runs under dryrun/forecasts/), plus forecasts/index.json listing every
released day with its files, sizes and hashes from the manifest.  Write-once:
a released object is never replaced (index.json is rewritten).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
from pathlib import Path

from . import store

RELEASE_PATTERN = re.compile(
    r"^(cams_\d{4}-\d{2}-\d{2}\.(zip|csv\.gz|csv)"
    r"|cams_slots_\d{4}-\d{2}-\d{2}\.csv"
    r"|contender_30d_rbc_\d{4}-\d{2}-\d{2}\.csv"
    r"|contender_g_\d{4}-\d{2}-\d{2}\.csv"
    r"|raw40_\d{4}-\d{2}-\d{2}\.csv\.gz"
    r"|manifest_\d{4}-\d{2}-\d{2}\.json(\.ots|\.complete\.ots)?)$")
LOOKBACK_DAYS = 14
RELEASE_AFTER = dt.timedelta(days=4)          # from 00 UTC of issue day D


def releasable(day: dt.date, now: dt.datetime) -> bool:
    return now >= dt.datetime.combine(day, dt.time(0), tzinfo=dt.timezone.utc) + RELEASE_AFTER


def release(s3, src_bucket: str, dst_bucket: str, work: Path, dry_run: bool, now: dt.datetime,
            days: int = LOOKBACK_DAYS) -> dict:
    root = "dryrun/" if dry_run else ""
    work = Path(work)
    report = {"released": [], "already": 0, "not_yet": []}
    for i in range(days + 1):
        day = now.date() - dt.timedelta(days=i)
        prefix = store.day_prefix("locked", day, dry_run)
        keys = [k for k in store.list_keys(s3, src_bucket, prefix) if RELEASE_PATTERN.match(k.rsplit("/", 1)[-1])]
        if not keys or not any(k.endswith(f"manifest_{day}.json") for k in keys):
            continue                                   # nothing locked that day
        if not releasable(day, now):
            report["not_yet"].append(str(day))
            continue
        for key in keys:
            dst = f"{root}forecasts/{day:%Y/%m/%d}/" + key.rsplit("/", 1)[-1]
            if store.exists(s3, dst_bucket, dst):
                report["already"] += 1
                continue
            local = store.get(s3, src_bucket, key, work / key)
            store.put(s3, dst_bucket, dst, local)
            report["released"].append(dst)
    report["index"] = write_index(s3, dst_bucket, work, root)
    return report


def write_index(s3, bucket: str, work: Path, root: str) -> str:
    """forecasts/index.json: every released day, its files and the manifest's hashes."""
    days = {}
    for key in store.list_keys(s3, bucket, root + "forecasts/"):
        name = key.rsplit("/", 1)[-1]
        m = re.search(r"(\d{4}-\d{2}-\d{2})", name)
        if name == "index.json" or not m:
            continue
        days.setdefault(m.group(1), {"files": []})["files"].append(key[len(root):])
    for day, entry in days.items():
        mkey = f"{root}forecasts/{day.replace('-', '/')}/manifest_{day}.json"
        if store.exists(s3, bucket, mkey):
            man = json.loads(store.get(s3, bucket, mkey, work / "index" / f"manifest_{day}.json").read_text())
            entry["sha256"] = {v["file"]: v["sha256"] for v in man.get("files", {}).values()}
            entry["locked_utc"] = man.get("locked_utc")
            entry["partial"] = man.get("partial", False)
    index = {"generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="minutes"),
             "licence": "CC BY 4.0. Contains modified Copernicus Atmosphere Monitoring Service Information 2024-2026.",
             "note": "Forecast files released after their last target time; each file's SHA-256 is in its day's "
                     "manifest, which was committed and timestamped before the 14:00 UTC deadline.",
             "days": dict(sorted(days.items()))}
    path = work / "index.json"
    path.write_text(json.dumps(index, indent=1) + "\n")
    key = root + "forecasts/index.json"
    store.put(s3, bucket, key, path, overwrite=True)
    return key


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="release_out")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    dst = os.environ.get("R2_PUBLIC_BUCKET")
    if not dst:
        print("R2_PUBLIC_BUCKET not set; nothing released")
        return 0
    report = release(store.client(), os.environ["R2_BUCKET"], dst, Path(a.out), a.dry_run,
                     dt.datetime.now(dt.timezone.utc))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
