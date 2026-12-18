"""Check a downloaded locked day against its manifest.

    python -m eaqf.verify_lock <folder>            # folder holding manifest_<day>.json and the files

Every file listed in the manifest ("files", and from schema 2 also "input_files",
the frozen daily observation files) is hashed AS STORED and compared with the
SHA-256 in the manifest.  Since schema 2 the CAMS table and the observation files
are gzipped (cams_<day>.csv.gz, observations_*.csv.gz): hash the .gz file itself,
for example `sha256sum cams_2026-11-22.csv.gz`; do not unpack it first.  Older days
(schema 1, no "schema_version") list plain .csv files and are checked the same way.
Files that are not in the folder are reported as "missing" (not an error by
themselves: the frozen daily files are stored under observations/, not with the lock).
Exit code 1 if any present file does not match.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import locking


def verify(folder: Path) -> tuple[list[tuple[str, str]], bool]:
    manifests = sorted(folder.glob("manifest_[0-9]*.json"))
    if len(manifests) != 1:
        raise SystemExit(f"expected exactly one manifest_<day>.json in {folder}, found {len(manifests)}")
    manifest = json.loads(manifests[0].read_text())
    entries = list(manifest["files"].values()) + manifest.get("input_files", [])
    rows, ok = [], True
    for e in entries:
        p = folder / e["file"]
        if not p.exists():
            rows.append((e["file"], "missing"))
        elif locking.sha256_file(p) == e["sha256"]:
            rows.append((e["file"], "ok"))
        else:
            rows.append((e["file"], "MISMATCH"))
            ok = False
    return rows, ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder")
    a = ap.parse_args(argv)
    rows, ok = verify(Path(a.folder))
    for name, status in rows:
        print(f"{status:9s} {name}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
