"""Complete pending OpenTimestamps proofs of locked manifests.

A proof made at lock time is pending: the calendar servers commit to it in a
Bitcoin block some hours later.  This step downloads each proof that has no
completed copy yet, runs `ots upgrade`, and stores the completed proof beside
it as manifest_<day>.json.complete.ots (the pending proof is kept unchanged).
Needs the `ots` command (package opentimestamps-client).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from . import store

COMPLETE_MARK = "BitcoinBlockHeaderAttestation"


def complete_name(key: str) -> str:
    return key[: -len(".json.ots")] + ".json.complete.ots"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="ots_out")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    s3, bucket = store.client(), os.environ["R2_BUCKET"]
    root = ("dryrun/" if a.dry_run else "") + "locked/"
    keys = store.list_keys(s3, bucket, root)
    have = set(keys)
    pending = [k for k in keys if k.endswith(".json.ots") and complete_name(k) not in have]
    out = Path(a.out)
    report = {"pending_before": len(pending), "completed": [], "still_pending": [], "errors": []}
    for k in pending:
        path = store.get(s3, bucket, k, out / k.replace("/", "_"))
        up = subprocess.run(["ots", "upgrade", str(path)], capture_output=True, text=True)
        info = subprocess.run(["ots", "info", str(path)], capture_output=True, text=True)
        if COMPLETE_MARK in info.stdout:
            store.put(s3, bucket, complete_name(k), path)
            report["completed"].append(k)
        elif up.returncode not in (0, 1):
            report["errors"].append(f"{k}: {(up.stderr or up.stdout)[-300:]}")
        else:
            report["still_pending"].append(k)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
