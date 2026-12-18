import datetime as dt
import tempfile
import unittest
from pathlib import Path

from eaqf import store


class FakeS3:
    def __init__(self):
        self.objects, self.order = {}, []

    def head_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            from botocore.exceptions import ClientError
            raise ClientError({"Error": {"Code": "404"}}, "HeadObject")
        return {}

    def upload_file(self, path, bucket, key):
        self.objects[(bucket, key)] = Path(path).read_bytes()
        self.order.append(key)


class Store(unittest.TestCase):
    def test_prefix(self):
        d = dt.date(2026, 11, 5)
        self.assertEqual(store.day_prefix("locked", d), "locked/2026/11/05/")
        self.assertEqual(store.day_prefix("observations", d, True), "dryrun/observations/2026/11/05/")
        self.assertEqual(store.day_prefix("backfill", d, True), "backfill/2026/11/05/")
        with self.assertRaises(ValueError):
            store.day_prefix("other", d)

    def test_missing_env(self):
        self.assertEqual(store.missing_env({"R2_BUCKET": "b"}),
                         ["R2_ACCOUNT_ID", "R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY"])

    def test_write_once_and_manifest_last(self):
        try:
            import botocore  # noqa: F401
        except ImportError:
            self.skipTest("botocore not installed")
        s3, d = FakeS3(), dt.date(2026, 11, 5)
        with tempfile.TemporaryDirectory() as t:
            files = []
            for n in ("manifest_2026-11-05.json", "cams_2026-11-05.zip", "cams_2026-11-05.csv"):
                p = Path(t) / n
                p.write_text(n)
                files.append(p)
            keys = store.put_day(s3, "b", "locked", d, files)
            self.assertEqual(keys[-1], "locked/2026/11/05/manifest_2026-11-05.json")
            self.assertEqual(len(s3.objects), 3)
            with self.assertRaises(store.AlreadyExists):
                store.put(s3, "b", keys[0], files[0])


if __name__ == "__main__":
    unittest.main()


class Deadline(unittest.TestCase):
    def test_deadline_and_coverage(self):
        import pandas as pd
        from eaqf import lock_day
        self.assertEqual(lock_day.deadline(dt.date(2026, 11, 16)).isoformat(), "2026-11-16T14:00:00+00:00")
        sl = pd.DataFrame({"variant": ["mos", "mos", "raw"], "pollutant": ["NO2", "NO2", "NO2"],
                           "slot": ["A", "A", "A"], "value_ugm3": [1.0, None, 2.0]})
        self.assertEqual(lock_day.mos_coverage(sl), {"NO2_A": {"stations": 2, "with_value": 1}})

    def test_real_run_refuses_after_deadline(self):
        import io, contextlib, json
        from unittest import mock
        from eaqf import lock_day
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = lock_day.main(["--date", "2020-01-01", "--out", tempfile.mkdtemp()])
        self.assertEqual(rc, 4)
        self.assertEqual(json.loads(buf.getvalue())["status"], "deadline passed")

    def _run_lock(self, lead_max, slots, hour, minute):
        import io, contextlib, json
        from unittest import mock
        from eaqf import lock_day
        day = dt.date(2026, 11, 21)
        summary = {"rows_in_scored_slots": 10, "lead_time_hour_max": lead_max, "slots_present": slots}
        now = dt.datetime(2026, 11, 21, hour, minute, tzinfo=dt.timezone.utc)
        buf = io.StringIO()
        with mock.patch.object(lock_day.capture_cams, "capture", return_value={"summary": summary}), \
                mock.patch.object(lock_day, "_now", return_value=now), contextlib.redirect_stdout(buf):
            rc = lock_day.main(["--date", str(day), "--no-store", "--dry-run", "--out", tempfile.mkdtemp()])
        return rc, json.loads(buf.getvalue())

    def test_lock_complete_forecast(self):
        rc, out = self._run_lock(95, ["A", "B", "C", "D"], 7, 37)
        self.assertEqual(rc, 0)
        self.assertEqual((out["status"], out["partial"], out["missing_slots"]), ("captured", False, []))

    def test_lock_incomplete_before_1307_waits(self):
        rc, out = self._run_lock(47, ["A", "B", "C"], 13, 6)
        self.assertEqual(rc, 0)
        self.assertEqual((out["status"], out["missing_slots"], out["lead_time_hour_max"]), ("incomplete", ["D"], 47))
        self.assertNotIn("partial", out)         # nothing was locked

    def test_lock_incomplete_from_1307_is_partial(self):
        for hour, minute in ((13, 7), (13, 37)):
            rc, out = self._run_lock(47, ["A", "B", "C"], hour, minute)
            self.assertEqual(rc, 0)
            self.assertEqual((out["status"], out["partial"], out["missing_slots"]), ("captured", True, ["D"]))

    def test_ots_names(self):
        from eaqf import ots_upgrade
        self.assertEqual(ots_upgrade.complete_name("dryrun/locked/2026/11/16/manifest_2026-11-16.json.ots"),
                         "dryrun/locked/2026/11/16/manifest_2026-11-16.json.complete.ots")
