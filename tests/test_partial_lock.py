"""The real manifest write of a partial lock (after 13:07 UTC, CAMS lead max 47): through lock_day.main,
store.put_day and the manifest builder, into a throw-away prefix, never locked/ or dryrun/locked/.

Always runs against an in-memory bucket.  With RUN_R2_TESTS=1 and the R2 credentials in the environment
(workflow test-partial-lock.yml) it runs against the real bucket under R2_TEST_PREFIX and deletes that
prefix afterwards."""
import contextlib
import datetime as dt
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

import fake_s3
import obs_fixtures as fx
from eaqf import capture_cams, lock_day, obs_freeze, store

UTC = dt.timezone.utc
DAY = dt.date(2026, 11, 21)


def cams_fixture(day):
    """CAMS table with leads 0..47 only (slots A, B, C), MOS and raw, for the fixture sampling points."""
    rows = []
    for i, r in enumerate(fx.stations().itertuples()):
        for lead in range(0, 48):
            valid = dt.datetime.combine(day, dt.time(0)) + dt.timedelta(hours=lead)
            for variant in ("mos", "raw"):
                rows.append((str(day), r.cams_station_id, r.country, r.pollutant.upper(), variant, lead,
                             valid.strftime("%Y-%m-%dT%H:%MZ"), capture_cams.SLOT_OF_LEAD.get(lead), 8 + i + lead * 0.05))
    return pd.DataFrame(rows, columns=capture_cams.COLUMNS)


def fake_capture(day, out_dir, countries=None, archive=None, gzip_table=False):
    df = cams_fixture(day)
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / f"cams_{day}.zip").write_bytes(b"PK test archive")
    capture_cams.write_canonical(df, Path(out_dir) / f"cams_{day}.csv.gz")
    return {"manifest": {}, "summary": capture_cams.summarise(df)}


def scenario(s3, bucket, prefix):
    """Runs the partial lock; returns (return code, printed report, stored manifest, stored keys)."""
    work = Path(tempfile.mkdtemp())
    log = {"errors": [], "urls": 1, "files": 1, "seconds": 1}
    allobs = fx.frozen_format(fx.all_hours(DAY, dt.datetime.combine(DAY, dt.time(0))))
    with mock.patch.object(obs_freeze, "mapped_points", return_value=len(fx.stations())):
        for k in (5, 4, 3):                       # three frozen days in the throw-away prefix
            day = DAY - dt.timedelta(days=k)
            res = obs_freeze.freeze_one(s3, bucket, day, obs_freeze.day_rows(allobs, day), log, work, True,
                                        dt.datetime(2026, 11, 21, 8, tzinfo=UTC), False, False)
            assert res["status"] == "frozen", res
    freeze_dir = work / "freeze_out"
    freeze_dir.mkdir()
    tail = obs_freeze.write_table(obs_freeze.tail_rows(allobs, DAY), freeze_dir / obs_freeze.tail_name(DAY))
    (freeze_dir / (tail.name + ".json")).write_text(json.dumps({"retrieved_utc": "2026-11-21T13:20:00+00:00", "rows": 1,
                                                                 "source": "test"}))
    buf = io.StringIO()
    with mock.patch.object(store, "client", return_value=s3), mock.patch.dict(os.environ, {"R2_BUCKET": bucket}), \
            mock.patch.object(capture_cams, "capture", side_effect=fake_capture), \
            mock.patch.object(lock_day, "_now", return_value=dt.datetime(2026, 11, 21, 13, 30, tzinfo=UTC)), \
            contextlib.redirect_stdout(buf):
        rc = lock_day.main(["--date", str(DAY), "--dry-run", "--out", str(work / "lock_out"), "--freeze-dir", str(freeze_dir)])
    report = json.loads(buf.getvalue())
    mkey = store.day_prefix("locked", DAY, True) + f"manifest_{DAY}.json"
    path = store.get(s3, bucket, mkey, work / "manifest.json")
    return rc, report, json.loads(path.read_text()), report["stored"]


class PartialLock(unittest.TestCase):
    def check(self, rc, report, manifest, stored, prefix):
        self.assertEqual(rc, 0)
        self.assertEqual((report["status"], report["partial"], report["missing_slots"]), ("locked", True, ["D"]))
        self.assertEqual(report["cams"]["lead_time_hour_max"], 47)
        self.assertEqual((manifest["partial"], manifest["missing_slots"], manifest["schema_version"]), (True, ["D"], 2))
        self.assertTrue(manifest["files"]["cams_table"]["file"].endswith(".csv.gz"))
        self.assertIn("contender_tail_observations", manifest["files"])
        self.assertNotIn("contender_input_observations", manifest["files"])
        self.assertEqual([e["day"] for e in manifest["input_files"]], ["2026-11-16", "2026-11-17", "2026-11-18"])
        self.assertEqual(manifest["contender_input"]["frozen_days_used"], 3)
        self.assertEqual(len(manifest["contender_input"]["frozen_days_missing"]), 28)
        self.assertEqual(manifest["late"], False)
        # nothing outside the throw-away prefix, in particular nothing under locked/ or dryrun/locked/
        self.assertTrue(all(k.startswith(prefix) for k in stored), stored)
        self.assertFalse([k for k in stored if k.startswith(("locked/", "dryrun/locked/"))])

    def test_in_memory_bucket(self):
        prefix = "test_tmp/unit/"
        s3 = fake_s3.FakeS3()
        with mock.patch.dict(os.environ, {"R2_TEST_PREFIX": prefix}):
            rc, report, manifest, stored = scenario(s3, "b", prefix)
        self.check(rc, report, manifest, stored, prefix)
        self.assertTrue(all(k.startswith(prefix) for k in s3.keys()))
        self.assertEqual(len([k for k in stored if "observations_tail" in k]), 1)

    @unittest.skipUnless(os.environ.get("RUN_R2_TESTS") == "1" and os.environ.get("R2_TEST_PREFIX"),
                         "real bucket test: set RUN_R2_TESTS=1 and R2_TEST_PREFIX (workflow test-partial-lock.yml)")
    def test_real_bucket_throwaway_prefix(self):
        prefix = os.environ["R2_TEST_PREFIX"].strip("/") + "/"
        self.assertTrue(prefix.startswith("test_tmp/"))
        s3, bucket = store.client(), os.environ["R2_BUCKET"]
        try:
            rc, report, manifest, stored = scenario(s3, bucket, prefix)
            self.check(rc, report, manifest, stored, prefix)
        finally:
            keys = store.list_keys(s3, bucket, prefix)
            for i in range(0, len(keys), 500):
                s3.delete_objects(Bucket=bucket, Delete={"Objects": [{"Key": k} for k in keys[i:i + 500]]})
        self.assertEqual(store.list_keys(s3, bucket, prefix), [])         # the test prefix is gone
        print("deleted", len(keys), "objects under", prefix)


if __name__ == "__main__":
    unittest.main()
