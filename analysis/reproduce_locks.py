"""Reproduce stored locks from their own stored inputs: the capture tables and the 30d-RBC file.

Reads a local mirror of the pipeline bucket (same key layout; fetched read-only, e.g. with
`npx wrangler r2 object get <bucket>/<key> --remote --pipe`) holding, for each issue day D, the lock's manifest,
cams_<D>.zip, cams_slots_<D>.csv, contender_30d_rbc_<D>.csv, the tail, the frozen observation days in its
input_files (with their sidecars) and the slot tables of D-32 ... D-1.  For each manifest it checks, with the code
of this checkout, that parse_zip -> cams_<D>.csv.gz -> cams_slots_<D>.csv and the 30d-RBC file are byte-identical
to the locked ones (SHA-256 in the manifest), and that the frozen inputs read are exactly the manifest's.
Usage: python analysis/reproduce_locks.py MIRROR_DIR [--prefix dryrun/locked]
"""
import argparse
import datetime as dt
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import fake_s3  # noqa: E402
from eaqf import capture_cams, capture_eea, contender, lock_day, obs_freeze  # noqa: E402


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mirror")
    ap.add_argument("--prefix", default="dryrun/locked")
    ap.add_argument("--work", default="reproduce_work")
    a = ap.parse_args()
    root, work = Path(a.mirror), Path(a.work)
    dry = a.prefix.startswith("dryrun/")
    s3 = fake_s3.FakeS3()
    for f in root.rglob("*"):
        if f.is_file():
            s3.put_bytes("b", str(f.relative_to(root)), f.read_bytes())
    smap = capture_eea.load_station_map()
    ok = True
    for mf in sorted(root.glob(f"{a.prefix}/*/*/*/manifest_*.json")):
        m = json.loads(mf.read_text())
        D = dt.date.fromisoformat(m["issue_date"])
        d = mf.parent
        w = work / str(D)
        w.mkdir(parents=True, exist_ok=True)
        res = {"issue_day": str(D), "pandas": pd.__version__}
        z = d / f"cams_{D}.zip"
        if z.exists():
            res["zip_equals_manifest"] = sha(z) == m["files"]["cams_archive"]["sha256"]
            t = capture_cams.write_canonical(capture_cams.parse_zip(z), w / f"cams_{D}.csv.gz")
            res["cams_table_equal"] = sha(t) == m["files"]["cams_table"]["sha256"]
            sl = capture_cams.write_canonical(contender.slot_table(pd.read_csv(t, dtype={"station_id": str})), w / f"cams_slots_{D}.csv")
            res["cams_slots_equal"] = sha(sl) == m["files"]["cams_slots"]["sha256"]
        today = pd.read_csv(d / f"cams_slots_{D}.csv", dtype={"station_id": str})
        past, found, missing = lock_day.load_past_slots(s3, "b", D, w, dry)
        frozen, entries, _, _ = obs_freeze.load_window(s3, "b", D, w, dry)
        res["frozen_inputs_equal_manifest"] = sorted((e["key"], e["sha256"]) for e in entries) == \
            sorted((e["key"], e["sha256"]) for e in m["input_files"])
        tail = obs_freeze.read_table(d / m["files"]["contender_tail_observations"]["file"])
        fc = contender.forecast(D, today, contender.build_history(past, pd.concat([frozen, tail], ignore_index=True), smap), smap)
        p = w / f"contender_30d_rbc_{D}.csv"
        contender.write(fc, p)
        res["contender_30d_rbc_equal"] = sha(p) == m["files"]["contender_30d_rbc"]["sha256"]
        res["history_slot_days"] = len(found)
        ok &= all(v for k, v in res.items() if k.endswith(("_equal", "_manifest")))
        print(json.dumps(res), flush=True)
    print(json.dumps({"all_reproduced": bool(ok)}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
