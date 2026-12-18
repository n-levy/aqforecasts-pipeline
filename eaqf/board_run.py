"""Recompute the board from every stored score file and store it.

board/board.json is replaced on each run (it is a derived summary; the score
files it is computed from are write-once).  A dated copy is kept under
board/history/.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path

import pandas as pd

from . import board, store


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="board_out")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    now = dt.datetime.now(dt.timezone.utc)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    s3, bucket = store.client(), os.environ["R2_BUCKET"]
    root = "dryrun/" if a.dry_run else ""
    keys = [k for k in store.list_keys(s3, bucket, root + "scores/") if k.rsplit("/", 1)[-1].startswith("scores_")]
    frames = [pd.read_csv(store.get(s3, bucket, k, out / "scores" / k.rsplit("/", 1)[-1])) for k in keys]
    scores = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=board.score.SCORE_COLUMNS)
    result = board.compute(scores, now)
    result["score_files"] = len(keys)
    result["mode"] = "dry run" if a.dry_run else "live"
    locks, partial = {}, set()
    for k in store.list_keys(s3, bucket, root + "locked/"):
        name = k.rsplit("/", 1)[-1]
        if name.startswith("manifest_") and name.endswith(".json"):
            day = dt.date.fromisoformat(name[len("manifest_"):-len(".json")])
            locks[day] = store.last_modified(s3, bucket, k)
            if json.loads(store.get(s3, bucket, k, out / "locks" / name).read_text()).get("partial"):
                partial.add(day)
    result["locks"] = board.lock_summary(locks, now.date(), partial)
    count_keys = [k for k in store.list_keys(s3, bucket, root + "scores/") if k.rsplit("/", 1)[-1].startswith("counts_")]
    counts = [pd.read_csv(store.get(s3, bucket, k, out / "counts" / k.rsplit("/", 1)[-1])) for k in count_keys]
    result["country_counts"] = board.country_summary(pd.concat(counts, ignore_index=True) if counts else None)
    path = out / "board.json"
    path.write_text(json.dumps(result, indent=1) + "\n")
    store.put(s3, bucket, root + "board/board.json", path, overwrite=True)
    store.put(s3, bucket, root + f"board/history/board_{now:%Y-%m-%d}.json", path, overwrite=True)
    brief = {k: result[k] for k in ("generated_utc", "first_target_date", "last_target_date", "weeks_complete_through",
                                    "label_verified_improvement", "score_files")}
    brief["locks"] = {k: v for k, v in result["locks"].items() if k != "days"}
    brief["aggregate"] = {k: v for k, v in result["aggregate"].items() if k != "series"}
    brief["cells"] = {c: {"days_scored": v["days_scored"], "rmse_benchmark": v["rmse_benchmark"],
                          "rmse_contender": v["rmse_contender"], "rmse_reduction": v["rmse_reduction"],
                          "weeks": v["sequence"]["weeks"]} for c, v in result["cells"].items()}
    print(json.dumps(brief, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
