"""Copy the publishable records from the bucket into a checkout of the public records branch.

Protocol §5: each day's manifest is committed to a public repository before the
14:00 UTC deadline, beside its OpenTimestamps proof.  This module copies, for
the recent days, what may be published (the workflow then commits and pushes):

  locked/YYYY/MM/DD/manifest_<day>.json[.ots | .complete.ots]   lock manifest and proofs
  scores/YYYY/MM/DD/scores_<target>.csv                         cell scores
  scores/YYYY/MM/DD/counts_<target>.csv                         scored points by country
  scores/YYYY/MM/DD/manifest_scores_<target>.json               scores manifest
  board/board.json                                              the board (replaced)

Forecast files and the paired tables are not copied: forecasts are released
after their last target time by a separate step, and the paired tables contain
EEA observation values, which are not republished until the EEA confirms terms.

Records are write-once: a file that already exists in the branch is never
replaced (except board.json); a stored object that differs from the published
copy is reported as a conflict.  In dry-run mode everything goes under dryrun/.
"""
from __future__ import annotations

import argparse
import datetime as dt
import filecmp
import json
import os
import re
import sys
from pathlib import Path

from . import store

PATTERNS = {
    "locked": re.compile(r"^manifest_\d{4}-\d{2}-\d{2}\.json(\.ots|\.complete\.ots)?$"),
    "scores": re.compile(r"^(scores|counts)_\d{4}-\d{2}-\d{2}T\d{2}\.csv$|^manifest_scores_\d{4}-\d{2}-\d{2}T\d{2}\.json$"),
}
LOOKBACK_DAYS = 10

README = """# Records of European Air Quality Forecasts

Written by the evaluation pipeline; do not edit by hand.

- `locked/YYYY/MM/DD/manifest_<day>.json`: SHA-256 of every file locked for that issue day,
  committed before the 14:00 UTC deadline; `.ots` is its OpenTimestamps proof
  (`.complete.ots` once anchored in a Bitcoin block).
- `scores/YYYY/MM/DD/`: cell scores, scored sampling points by country, and a manifest per target time.
- `board/board.json`: the board, recomputed after each scoring run.
- `dryrun/`: the same layout for test runs before the record started; never part of the record.

Files are write-once; the git history shows when each was added.
"""


def recent_day_prefixes(root: str, kind: str, today: dt.date, days: int) -> list[str]:
    return [f"{root}{kind}/{today - dt.timedelta(days=i):%Y/%m/%d}/" for i in range(days + 1)]


def sync(s3, bucket: str, repo: Path, dry_run: bool, today: dt.date, days: int = LOOKBACK_DAYS) -> dict:
    root = "dryrun/" if dry_run else ""
    repo = Path(repo)
    report = {"added": [], "unchanged": 0, "conflicts": [], "board": None}
    if not (repo / "README.md").exists():
        (repo / "README.md").write_text(README)
        report["added"].append("README.md")
    for kind, pattern in PATTERNS.items():
        for prefix in recent_day_prefixes(root, kind, today, days):
            for key in store.list_keys(s3, bucket, prefix):
                if not pattern.match(key.rsplit("/", 1)[-1]):
                    continue
                dest = repo / key
                if dest.exists():
                    tmp = store.get(s3, bucket, key, repo.parent / ".publish_tmp" / key)
                    if filecmp.cmp(tmp, dest, shallow=False):
                        report["unchanged"] += 1
                    else:
                        report["conflicts"].append(key)
                    tmp.unlink()
                    continue
                store.get(s3, bucket, key, dest)
                report["added"].append(key)
    board_key = root + "board/board.json"
    if store.exists(s3, bucket, board_key):
        store.get(s3, bucket, board_key, repo / board_key)
        report["board"] = board_key
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", required=True, help="checkout of the records branch")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--days", type=int, default=LOOKBACK_DAYS)
    a = ap.parse_args(argv)
    today = dt.datetime.now(dt.timezone.utc).date()
    report = sync(store.client(), os.environ["R2_BUCKET"], Path(a.repo), a.dry_run, today, a.days)
    print(json.dumps(report, indent=2))
    return 1 if report["conflicts"] else 0


if __name__ == "__main__":
    sys.exit(main())
