"""Daily freeze of EEA observations (one download a day, all hours).

On issue day D the freeze step downloads the EEA up-to-date data once and
freezes calendar day D-3 (UTC; an hourly value is labelled with the END of its
hour, so day X holds the labels X 00:00 ... X 23:00): one write-once file
observations_<X>.csv.gz plus a small sidecar manifest_observations_<X>.json
with its SHA-256, the freezing time and the age of the day's last hour (about
57 h or more).  Scoring reads these files and downloads nothing.

Days missing between the first frozen day and D-3 (an earlier run failed) are
frozen in date order in the same download, with their age recorded.  The very
first run needs `--bootstrap`, which freezes the BOOTSTRAP_DAYS days before D-3
(flagged "backfilled": true, retrieval time recorded).

The contender window ends 48 h before each slot's valid time, so it needs hours
up to D-1 00 UTC, newer than D-3.  The same download therefore yields a small
tail file, observations_tail_<D>.csv.gz: the values labelled D-2 00:00, D-2 16:00
and D-1 00:00, as available now (exactly the contender's inputs beyond D-3).  The lock stores it with the lock (write-once, hashed in its
manifest).  It is used only for the contender window, never for scoring.

A day is not frozen (and the run exits 1, so it shows) if any file failed to
download or fewer than MIN_POINT_SHARE of the mapped sampling points report: a
frozen file is never replaced.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

from . import capture_eea, locking, store

FREEZE_LAG_DAYS = 3              # day D-3 is frozen on issue day D
BOOTSTRAP_DAYS = 33              # days before the first normal freeze, frozen by --bootstrap
WINDOW_DAYS = 33                 # contender window: frozen days D-33 ... D-3 (as the old download: D-33 00:00)
# The tail holds exactly the newest values the contender window uses: (days before D, UTC hour) =
# slot C at D-2 00:00, slot B at D-2 16:00, slot D at D-1 00:00 (slot A needs nothing newer than D-3 16:00).
TAIL_LABELS = ((2, 0), (2, 16), (1, 0))
MIN_POINT_SHARE = 0.3            # share of mapped (sampling point, pollutant) pairs that must report on a frozen day
TIME_FORMAT = "%Y-%m-%dT%H:%MZ"
COLUMNS = ["station_id", "country", "pollutant", "target_time", "obs", "n_records", "cams_station_id"]
DTYPES = {"station_id": str, "cams_station_id": str, "country": str}


def data_name(day) -> str:
    return f"observations_{day}.csv.gz"


def sidecar_name(day) -> str:
    return f"manifest_observations_{day}.json"


def tail_name(issue_day) -> str:
    return f"observations_tail_{issue_day}.csv.gz"


def _prefix(day: dt.date, dry_run: bool) -> str:
    return store.day_prefix("observations", day, dry_run)


def daterange(first: dt.date, last: dt.date) -> list[dt.date]:
    return [first + dt.timedelta(days=k) for k in range((last - first).days + 1)]


def existing_days(s3, bucket, dry_run: bool) -> set[dt.date]:
    """Days that have a frozen file (the sidecar is written last, so it marks a complete day)."""
    root = store.day_prefix("observations", dt.date(2000, 1, 1), dry_run).rsplit("/", 4)[0] + "/"
    days = set()
    for key in store.list_keys(s3, bucket, root):
        name = key.rsplit("/", 1)[-1]
        if name.startswith("manifest_observations_") and name.endswith(".json"):
            days.add(dt.date.fromisoformat(name[len("manifest_observations_"):-len(".json")]))
    return days


# ----- tables -------------------------------------------------------------

def to_frozen_format(obs: pd.DataFrame) -> pd.DataFrame:
    """Normalised, mapped observations -> the stored columns (time as text)."""
    out = obs.assign(target_time=pd.to_datetime(obs["target_time"], utc=True).dt.strftime(TIME_FORMAT))
    return out[COLUMNS].sort_values(["pollutant", "station_id", "target_time"], kind="mergesort").reset_index(drop=True)


def write_table(df: pd.DataFrame, path) -> Path:
    """Reproducible gzip; floats are written in full (no rounding), so the contender
    computed from stored files equals the one computed from the download."""
    return locking.write_csv_gz(df, path)


def read_table(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=DTYPES, float_precision="round_trip")


def day_rows(frozen: pd.DataFrame, day: dt.date) -> pd.DataFrame:
    return frozen[frozen["target_time"].str.startswith(str(day))].reset_index(drop=True)


def tail_labels(issue_day: dt.date) -> list[str]:
    return [f"{issue_day - dt.timedelta(days=k)}T{h:02d}:00Z" for k, h in TAIL_LABELS]


def tail_rows(frozen: pd.DataFrame, issue_day: dt.date) -> pd.DataFrame:
    return frozen[frozen["target_time"].isin(tail_labels(issue_day))].reset_index(drop=True)


# ----- download ------------------------------------------------------------

def download(first_day: dt.date, last_label: dt.datetime, countries=None, retrieve=capture_eea.retrieve):
    """One EEA download: every hourly value labelled from first_day 00:00 to last_label
    (UTC, naive), all pollutants, sampling points of data/station_map.csv only.
    Returns (table in stored format, fetch log with timing)."""
    smap = capture_eea.load_station_map()
    start = dt.datetime.combine(first_day, dt.time(0))
    pad = dt.timedelta(hours=1)     # the service selects by period start; the hour labelled 00:00 starts the evening before

    def transform(frame):
        return capture_eea.attach_cams_station(capture_eea.normalise(frame, start, last_label), smap)

    t0 = time.time()
    raw, log = retrieve(countries or capture_eea.COUNTRY_CODES, start - pad, last_label, transform=transform)
    log = dict(log, seconds=round(time.time() - t0),
               urls=int(sum(c["urls"] for c in log["countries"].values())),
               files=int(sum(c["files"] for c in log["countries"].values())))
    if raw is None or raw.empty:
        return pd.DataFrame(columns=COLUMNS), log
    return to_frozen_format(raw), log


def mapped_points() -> int:
    m = capture_eea.load_station_map()
    return int(len(m[["station_id", "pollutant"]].drop_duplicates()))


# ----- freezing -------------------------------------------------------------

def freeze_one(s3, bucket, day: dt.date, rows: pd.DataFrame, log: dict, out: Path, dry_run: bool,
               now: dt.datetime, backfilled: bool, catch_up: bool) -> dict:
    """Store one day, write-once.  Returns a report entry; stores nothing if the day fails the checks."""
    points = int(len(rows[["station_id", "pollutant"]].drop_duplicates())) if len(rows) else 0
    share = points / max(mapped_points(), 1)
    if log["errors"]:
        return {"status": "not frozen", "reason": f"{len(log['errors'])} files failed to download: {log['errors'][:2]}"}
    if share < MIN_POINT_SHARE:
        return {"status": "not frozen", "reason": f"only {points} sampling points report ({share:.2f} of the mapped ones)"}
    path = write_table(rows, out / data_name(day))
    entry = locking.file_entry(path)
    last_hour = dt.datetime.combine(day, dt.time(23), tzinfo=dt.timezone.utc)
    side = {
        "schema_version": locking.SCHEMA_VERSION, "kind": "observations_frozen", "day": str(day),
        **entry, "rows": int(len(rows)), "sampling_points": points, "point_share": round(share, 3),
        "hours": int(rows["target_time"].str[11:13].nunique()),
        "frozen_utc": now.isoformat(timespec="seconds"),
        "age_hours": round((now - last_hour).total_seconds() / 3600, 1),
        "backfilled": backfilled, "catch_up": catch_up,
        "source": {"dataset": "EEA up-to-date (E2a, unverified)", "urls": log["urls"], "files": log["files"],
                   "errors": 0, "download_seconds": log["seconds"]},
    }
    side_path = out / sidecar_name(day)
    side_path.write_bytes(locking.manifest_bytes(side))
    prefix = _prefix(day, dry_run)
    try:
        store.put(s3, bucket, prefix + path.name, path)
        store.put(s3, bucket, prefix + side_path.name, side_path)      # last: marks the day complete
    except store.AlreadyExists:
        return {"status": "exists (written by another run)"}
    return {"status": "frozen", "rows": side["rows"], "sampling_points": points, "age_hours": side["age_hours"],
            "sha256": entry["sha256"], "backfilled": backfilled, "catch_up": catch_up}


def run(s3, bucket, issue_day: dt.date, out: Path, dry_run: bool, now: dt.datetime, bootstrap: bool = False,
        countries=None, download_fn=download, clock=None) -> tuple[dict, int]:
    """`now` is the time the run started; `clock()`, if given, is read after the download for the
    freezing time and the ages (tests pass a fixed `now` and no clock)."""
    out.mkdir(parents=True, exist_ok=True)
    target = issue_day - dt.timedelta(days=FREEZE_LAG_DAYS)
    existing = existing_days(s3, bucket, dry_run)
    report = {"issue_day": str(issue_day), "now_utc": now.isoformat(timespec="seconds"), "frozen_days_in_bucket": len(existing)}
    if bootstrap:
        days = [d for d in daterange(target - dt.timedelta(days=BOOTSTRAP_DAYS), target - dt.timedelta(days=1)) if d not in existing]
        report["mode"] = "bootstrap"
    elif not existing:
        report.update(mode="normal", status="not bootstrapped: no frozen day yet; run the bootstrap first", days={})
        return report, 0
    else:
        days = [d for d in daterange(min(existing), target) if d not in existing]
        report["mode"] = "normal"
    if not days:
        report.update(status="nothing to freeze", days={})
        return report, 0
    last_label = dt.datetime.combine(issue_day - dt.timedelta(days=1), dt.time(0))     # newest tail value: D-1 00:00
    if bootstrap:
        last_label = dt.datetime.combine(days[-1], dt.time(23))
    frozen, log = download_fn(days[0], last_label, countries)
    now_dl = clock() if clock else now
    report["download"] = {"first_label": f"{days[0]}T00:00", "last_label": last_label.isoformat(timespec="minutes"),
                          "urls": log["urls"], "files": log["files"], "errors": len(log["errors"]), "seconds": log["seconds"]}
    results, failed = {}, 0
    for day in days:
        res = freeze_one(s3, bucket, day, day_rows(frozen, day), log, out, dry_run, now_dl,
                         backfilled=bootstrap, catch_up=(not bootstrap and day != target))
        results[str(day)] = res
        failed += res["status"] == "not frozen"
    report["days"] = results
    if not bootstrap:
        tail = tail_rows(frozen, issue_day)
        path = write_table(tail, out / tail_name(issue_day))
        info = {"issue_day": str(issue_day), "retrieved_utc": now_dl.isoformat(timespec="seconds"), "rows": int(len(tail)),
                "source": "freeze step download", "urls": log["urls"], "files": log["files"], "errors": len(log["errors"]),
                "download_seconds": log["seconds"], **locking.file_entry(path)}
        (out / (tail_name(issue_day) + ".json")).write_text(json.dumps(info, indent=1) + "\n")
        report["tail"] = {k: info[k] for k in ("rows", "sha256")}
    return report, (1 if failed else 0)


# ----- reading frozen files (lock and scoring) -------------------------------

def read_sidecar(s3, bucket, day: dt.date, work: Path, dry_run: bool) -> dict | None:
    prefix = _prefix(day, dry_run)
    if not store.exists(s3, bucket, prefix + sidecar_name(day)):
        return None
    return json.loads(store.get(s3, bucket, prefix + sidecar_name(day), work / "frozen" / sidecar_name(day)).read_text())


def read_frozen_day(s3, bucket, day: dt.date, work: Path, dry_run: bool):
    """Download and verify one frozen day.  Returns (DataFrame, sidecar dict, key) or None if not frozen."""
    prefix = _prefix(day, dry_run)
    if not store.exists(s3, bucket, prefix + sidecar_name(day)):
        return None
    side = json.loads(store.get(s3, bucket, prefix + sidecar_name(day), work / "frozen" / sidecar_name(day)).read_text())
    path = store.get(s3, bucket, prefix + data_name(day), work / "frozen" / data_name(day))
    if locking.sha256_file(path) != side["sha256"]:
        raise RuntimeError(f"frozen file {prefix + data_name(day)} does not match its recorded SHA-256")
    return read_table(path), side, prefix + data_name(day)


def load_window(s3, bucket, issue_day: dt.date, work: Path, dry_run: bool, available: set | None = None):
    """Frozen days D-33 ... D-3 for the contender.  Returns (table, input file entries, missing days,
    unreadable days).  A day whose file does not match its recorded hash is left out and reported,
    so that one bad file cannot stop the lock."""
    frames, entries, missing, unreadable = [], [], [], []
    have = existing_days(s3, bucket, dry_run) if available is None else available
    for day in daterange(issue_day - dt.timedelta(days=WINDOW_DAYS), issue_day - dt.timedelta(days=FREEZE_LAG_DAYS)):
        if day not in have:
            missing.append(str(day))
            continue
        try:
            df, side, key = read_frozen_day(s3, bucket, day, work, dry_run)
        except RuntimeError:
            unreadable.append(str(day))
            continue
        frames.append(df)
        entries.append({"role": "observations_frozen_day", "day": str(day), "key": key, "file": side["file"],
                        "bytes": side["bytes"], "sha256": side["sha256"], "frozen_utc": side["frozen_utc"],
                        "age_hours": side["age_hours"], "backfilled": side["backfilled"]})
    table = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)
    return table, entries, missing, unreadable


def tail_for_lock(issue_day: dt.date, freeze_dir, work: Path, now: dt.datetime, countries=None, download_fn=download):
    """The lock-time tail: the file the freeze step wrote in this job, else a download of its own.
    Returns (path, info dict)."""
    freeze_dir = Path(freeze_dir) if freeze_dir else None
    if freeze_dir and (freeze_dir / tail_name(issue_day)).exists() and (freeze_dir / (tail_name(issue_day) + ".json")).exists():
        info = json.loads((freeze_dir / (tail_name(issue_day) + ".json")).read_text())
        return freeze_dir / tail_name(issue_day), info
    first = issue_day - dt.timedelta(days=max(k for k, _ in TAIL_LABELS))
    last_label = dt.datetime.combine(issue_day - dt.timedelta(days=1), dt.time(0))
    frozen, log = download_fn(first, last_label, countries)
    tail = tail_rows(frozen, issue_day)
    path = write_table(tail, work / tail_name(issue_day))
    info = {"issue_day": str(issue_day), "retrieved_utc": now.isoformat(timespec="seconds"), "rows": int(len(tail)),
            "source": "downloaded by the lock", "urls": log["urls"], "files": log["files"], "errors": len(log["errors"]),
            "download_seconds": log["seconds"], **locking.file_entry(path)}
    return path, info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="freeze_out")
    ap.add_argument("--date", help="issue day YYYY-MM-DD (default: today, UTC)")
    ap.add_argument("--dry-run", action="store_true", help="read and store under dryrun/")
    ap.add_argument("--bootstrap", action="store_true", help="freeze the days before the first normal freeze, once")
    ap.add_argument("--countries", help="EEA ISO codes, comma-separated subset, for tests")
    a = ap.parse_args(argv)
    now = dt.datetime.now(dt.timezone.utc)
    day = dt.date.fromisoformat(a.date) if a.date else now.date()
    cc = [c.strip().upper() for c in a.countries.split(",")] if a.countries else None
    report, rc = run(store.client(), os.environ["R2_BUCKET"], day, Path(a.out), a.dry_run, now, a.bootstrap, cc,
                     clock=lambda: dt.datetime.now(dt.timezone.utc))
    print(json.dumps(report, indent=2))
    return rc


if __name__ == "__main__":
    sys.exit(main())
