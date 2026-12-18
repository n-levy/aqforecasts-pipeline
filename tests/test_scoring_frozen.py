import contextlib
import datetime as dt
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

import fake_s3
from eaqf import capture_eea, contender, locking, obs_freeze, score, score_run

UTC = dt.timezone.utc


class ScoreFromFrozen(unittest.TestCase):
    def setUp(self):
        import test_score as ts
        self.ts = ts
        self.s3, self.out = fake_s3.FakeS3(), Path(tempfile.mkdtemp())
        p = mock.patch.object(obs_freeze, "mapped_points", return_value=40)
        p.start()
        self.addCleanup(p.stop)

    def frozen_table(self):
        parts = []
        for t, v in ((self.ts.T00, 12.0), (self.ts.T16, 13.0), (self.ts.T16 + dt.timedelta(hours=1), 99.0)):
            o = self.ts.obs_table(t, value=v)
            parts.append(o.assign(country="XX", n_records=1, cams_station_id=[f"XX{i:04d}A" for i in range(len(o))]))
        return obs_freeze.to_frozen_format(pd.concat(parts, ignore_index=True))

    def test_cells_equal_old_inputs(self):
        T = self.ts.T16
        stamp = "2026-11-16T16:00Z"
        a, b = dt.date(2026, 11, 16), dt.date(2026, 11, 15)
        fc = {a: self.ts.contender_table(a, "A", stamp), b: self.ts.contender_table(b, "B", stamp, mos=16.0, k=15.0)}
        sl = {a: self.ts.slots_table(a, "A", stamp), b: None}
        old = score.cell_scores(T, score.paired_table(T, self.ts.obs_table(T, value=13.0), fc, sl))
        table = obs_freeze.read_table(obs_freeze.write_table(self.frozen_table(), self.out / "f.csv.gz"))
        new = score.cell_scores(T, score.paired_table(T, score_run.observations_at(table, T), fc, sl))
        pd.testing.assert_frame_equal(old, new, check_exact=True)
        self.assertEqual(old.set_index(["pollutant", "slot"]).loc[("no2", "A")].status, "scored")

    def test_score_run_reads_frozen_files_downloads_nothing_and_is_harmless_twice(self):
        ts = self.ts
        day = dt.date(2026, 11, 16)
        log = {"errors": [], "urls": 1, "files": 1, "seconds": 1}
        res = obs_freeze.freeze_one(self.s3, "b", day, obs_freeze.day_rows(self.frozen_table(), day), log, self.out, True,
                                    dt.datetime(2026, 11, 19, 8, tzinfo=UTC), False, False)
        self.assertEqual(res["status"], "frozen")
        issue = dt.date(2026, 11, 15)
        fc = pd.concat([ts.contender_table(issue, "B", "2026-11-16T16:00Z", mos=16.0, k=15.0),
                        ts.contender_table(issue, "C", "2026-11-16T00:00Z", mos=16.0, k=15.0)], ignore_index=True)
        path = self.out / "c.csv"
        contender.write(fc, path)
        prefix = "dryrun/locked/2026/11/15/"
        self.s3.put_bytes("b", prefix + "contender_30d_rbc_2026-11-15.csv", path.read_bytes())
        self.s3.put_bytes("b", prefix + "manifest_2026-11-15.json", b"{}", when=dt.datetime(2026, 11, 15, 7, tzinfo=UTC))
        now = dt.datetime(2026, 11, 22, 9)
        with mock.patch.object(capture_eea, "retrieve", side_effect=AssertionError("EEA download")), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(score_run.run(self.s3, "b", now, self.out, True), 0)
            keys = self.s3.keys()
            for tag in ("2026-11-16T00", "2026-11-16T16"):
                self.assertIn(f"dryrun/scores/2026/11/16/scores_{tag}.csv", keys)
                self.assertIn(f"dryrun/scores/2026/11/16/manifest_scores_{tag}.json", keys)
            self.assertFalse([k for k in keys if "observations_2026-11-16T" in k])        # no per-target snapshot any more
            man = json.loads(self.s3.objects[("b", "dryrun/scores/2026/11/16/manifest_scores_2026-11-16T16.json")])
            self.assertEqual(man["observations_source"]["sha256"], res["sha256"])
            self.assertEqual(man["schema_version"], locking.SCHEMA_VERSION)
            puts = self.s3.puts
            self.assertEqual(score_run.run(self.s3, "b", now, self.out, True), 0)        # second run
        self.assertEqual(self.s3.puts, puts)

    def test_catch_up_day_is_scored_and_carries_its_age(self):
        day = dt.date(2026, 11, 16)
        log = {"errors": [], "urls": 1, "files": 1, "seconds": 1}
        res = obs_freeze.freeze_one(self.s3, "b", day, obs_freeze.day_rows(self.frozen_table(), day), log, self.out, True,
                                    dt.datetime(2026, 11, 21, 8, tzinfo=UTC), False, True)      # frozen late: an earlier run failed
        self.assertEqual((res["status"], res["catch_up"], res["age_hours"]), ("frozen", True, 105.0))
        issue = dt.date(2026, 11, 15)
        path = self.out / "c.csv"
        contender.write(self.ts.contender_table(issue, "B", "2026-11-16T16:00Z", mos=16.0, k=15.0), path)
        self.s3.put_bytes("b", "dryrun/locked/2026/11/15/contender_30d_rbc_2026-11-15.csv", path.read_bytes())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(score_run.run(self.s3, "b", dt.datetime(2026, 11, 22, 9), self.out, True), 0)
        report = json.loads(buf.getvalue())
        self.assertEqual(report["backfilled_days_not_scored"], 0)
        self.assertEqual(report["targets"]["2026-11-16T16"]["status"], {"scored": 1, "no locked forecast": 7})
        man = json.loads(self.s3.objects[("b", "dryrun/scores/2026/11/16/manifest_scores_2026-11-16T16.json")])
        self.assertEqual((man["observations_source"]["age_hours"], man["observations_source"]["catch_up"],
                          man["observations_source"]["backfilled"]), (105.0, True, False))

    def test_backfilled_days_are_not_scored(self):
        day = dt.date(2026, 11, 16)
        log = {"errors": [], "urls": 1, "files": 1, "seconds": 1}
        obs_freeze.freeze_one(self.s3, "b", day, obs_freeze.day_rows(self.frozen_table(), day), log, self.out, True,
                              dt.datetime(2026, 11, 19, 8, tzinfo=UTC), True, False)       # bootstrap day
        issue = dt.date(2026, 11, 15)
        path = self.out / "c.csv"
        contender.write(self.ts.contender_table(issue, "B", "2026-11-16T16:00Z"), path)
        self.s3.put_bytes("b", "dryrun/locked/2026/11/15/contender_30d_rbc_2026-11-15.csv", path.read_bytes())
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(score_run.run(self.s3, "b", dt.datetime(2026, 11, 22, 9), self.out, True), 0)
        self.assertEqual(json.loads(buf.getvalue())["backfilled_days_not_scored"], 1)
        self.assertFalse([k for k in self.s3.keys() if "/scores/" in k])




if __name__ == "__main__":
    unittest.main()
