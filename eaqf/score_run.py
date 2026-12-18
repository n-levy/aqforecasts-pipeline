"""Score every target time whose observation day is frozen and not yet scored.

No download: the truth comes from the frozen daily observation files
(observations_<day>.csv.gz, written by `obs_freeze`, one per calendar day,
write-once).  A target 00 or 16 UTC on day X is scored once day X is frozen
(on day X+3 at the first lock-day run, about 80 h after a 00 UTC target and 72 h
after a 16 UTC one).  For each target the run stores, write-once: the paired
table and the cell scores (scores/), the scored sampling points per country
(counts_<target>.csv) and a small manifest with their hashes and
the frozen file used (key, SHA-256, freezing time).  A target for which no
forecast was locked is skipped and stores nothing.  A lock whose manifest
reached the bucket after the 14:00 UTC deadline of its issue day counts as not
locked (the bucket's own write time is used).  Days frozen by the bootstrap
("backfilled": true) are history for the contender window and are not scored.
Running it twice is harmless: a
scored target is skipped, and a write-once object written meanwhile by another
run is left alone.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

import pandas as pd

from . import lock_day, locking, obs_freeze, score, store

LOOKBACK_DAYS = 14          # frozen days older than this (relative to today) are not looked at


def _read_locked(s3, bucket, issue: dt.date, name: str, work: Path, dry_run: bool):
    key, df = store.get_csv(s3, bucket, store.day_prefix("locked", issue, dry_run), name, work / "locked",
                            dtype={"station_id": str, "cams_station_id": str})
    return df


def observations_at(table: pd.DataFrame, target: dt.datetime) -> pd.DataFrame:
    """The rows of a frozen day that are labelled with the target time (times as UTC timestamps)."""
    o = table[table["target_time"] == target.strftime(obs_freeze.TIME_FORMAT)]
    return o.assign(target_time=pd.to_datetime(o["target_time"], utc=True))


def targets_of(day: dt.date) -> list[dt.datetime]:
    return [dt.datetime.combine(day, dt.time(h)) for h in score.TARGET_HOURS]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="score_out")
    ap.add_argument("--dry-run", action="store_true", help="read and store under dryrun/")
    ap.add_argument("--now", help="pretend time YYYY-MM-DDTHH (UTC), for tests")
    a = ap.parse_args(argv)
    now = dt.datetime.strptime(a.now, "%Y-%m-%dT%H") if a.now else dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    s3, bucket = store.client(), os.environ["R2_BUCKET"]
    return run(s3, bucket, now, out, a.dry_run)


def run(s3, bucket, now: dt.datetime, out: Path, dry_run: bool) -> int:
    def tag(t):
        return t.strftime("%Y-%m-%dT%H")

    recent = sorted(d for d in obs_freeze.existing_days(s3, bucket, dry_run)
                    if d >= now.date() - dt.timedelta(days=LOOKBACK_DAYS))
    # days downloaded by the bootstrap are history for the contender window; they are not scored
    backfilled = [d for d in recent if obs_freeze.read_sidecar(s3, bucket, d, out, dry_run)["backfilled"]]
    frozen_days = [d for d in recent if d not in backfilled]
    pending = [t for d in frozen_days for t in targets_of(d)
               if not store.exists(s3, bucket, store.day_prefix("scores", t.date(), dry_run) + f"manifest_scores_{tag(t)}.json")]
    report = {"now_utc": now.isoformat(timespec="minutes"), "frozen_days_considered": len(frozen_days),
              "backfilled_days_not_scored": len(backfilled),
              "pending": [tag(t) for t in pending], "targets": {}}
    if not pending:
        print(json.dumps(report, indent=2))
        return 0

    days_cache = {}

    def frozen_day(day):
        if day not in days_cache:
            days_cache[day] = obs_freeze.read_frozen_day(s3, bucket, day, out, dry_run)
        return days_cache[day]

    cache = {}

    def locked(issue, name):
        if (issue, name) not in cache:
            cache[(issue, name)] = _read_locked(s3, bucket, issue, name.format(d=issue), out, dry_run)
        return cache[(issue, name)]

    late_cache = {}

    def lock_was_late(issue):
        if issue not in late_cache:
            key = store.day_prefix("locked", issue, dry_run) + f"manifest_{issue}.json"
            t = store.last_modified(s3, bucket, key)
            late_cache[issue] = t is not None and t > lock_day.deadline(issue)
        return late_cache[issue]

    def contender_of(issue):
        """The contender the lock designated (protocol v1: PR30, contender_g_<D>.csv), as the scoring columns;
        locks without a designation (before the RAW step) hold 30d-RBC only."""
        key = store.day_prefix("locked", issue, dry_run) + f"manifest_{issue}.json"
        if not store.exists(s3, bucket, key):
            return locked(issue, "contender_30d_rbc_{d}.csv")
        man = json.loads(store.get(s3, bucket, key, out / "locked" / f"manifest_{issue}.json").read_text())
        c = man.get("contender")
        if not c:
            return locked(issue, "contender_30d_rbc_{d}.csv")
        df = locked(issue, c["file_role"] + "_{d}.csv")
        return None if df is None else df.rename(columns={c["value_column"]: "contender_ugm3"})

    for t in pending:
        issues = set(score.issue_dates(t).values())
        late = {i for i in issues if lock_was_late(i)}
        fc = {i: (None if i in late else contender_of(i)) for i in issues}
        sl = {i: locked(i, "cams_slots_{d}.csv") for i in issues}
        if all(v is None for v in fc.values()):
            # nothing was locked for this target; nothing is stored, and the board
            # reads the absence as a missed day
            report["targets"][tag(t)] = {"status": "no locked forecast; skipped",
                                         "late_locks": sorted(str(i) for i in late)}
            continue
        table, side, key = frozen_day(t.date())
        o = observations_at(table, t)
        paired = score.paired_table(t, o, fc, sl)
        cells = score.cell_scores(t, paired)
        late_slots = [slot for slot, i in score.issue_dates(t).items() if i in late]
        cells.loc[cells["slot"].isin(late_slots), "status"] = "lock after deadline"
        files = {"paired": out / f"paired_{tag(t)}.csv", "scores": out / f"scores_{tag(t)}.csv",
                 "counts": out / f"counts_{tag(t)}.csv"}
        paired.to_csv(files["paired"], index=False, float_format="%.4f", lineterminator="\n")
        cells.to_csv(files["scores"], index=False, float_format="%.6f", lineterminator="\n")
        score.country_counts(paired, cells).to_csv(files["counts"], index=False, lineterminator="\n")
        manifest = locking.build_manifest(tag(t), files)
        manifest["kind"] = "scores"
        frozen_utc = dt.datetime.fromisoformat(side["frozen_utc"])
        manifest["observations_source"] = {"frozen_day": side["day"], "key": key, "sha256": side["sha256"],
                                           "frozen_utc": side["frozen_utc"], "age_hours": side["age_hours"],
                                           "backfilled": side["backfilled"], "catch_up": side.get("catch_up", False)}
        manifest["observations_retrieved_utc"] = side["frozen_utc"]
        manifest["hours_after_target"] = round((frozen_utc.replace(tzinfo=None) - t).total_seconds() / 3600, 2)
        mpath = out / f"manifest_scores_{tag(t)}.json"
        mpath.write_bytes(locking.manifest_bytes(manifest))
        try:
            store.put_day(s3, bucket, "scores", t.date(), list(files.values()) + [mpath], dry_run)
        except store.AlreadyExists:        # another run scored this target meanwhile
            report["targets"][tag(t)] = {"status": "already scored by another run"}
            continue
        scored = cells[cells["status"] == "scored"]
        report["targets"][tag(t)] = {
            "hours_after_target": manifest["hours_after_target"],
            "observations": int(len(o)),
            "status": cells["status"].value_counts().to_dict(),
            "cells": {f"{r.pollutant}_{r.slot}": {"n": int(r.n), "rmse_b": round(r.mse_b ** 0.5, 2),
                                                  "rmse_k": round(r.mse_k ** 0.5, 2), "r_mse": round(r.r_mse, 4)}
                      for r in scored.itertuples()},
        }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
