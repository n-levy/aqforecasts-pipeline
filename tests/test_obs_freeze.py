import datetime as dt
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

import fake_s3
import obs_fixtures as fx
from eaqf import capture_eea, contender, obs_freeze

D = dt.date(2026, 11, 21)
UTC = dt.timezone.utc
NPOINTS = 12                      # sampling points in the fixtures


def downloader(frame_all, calls):
    stored = fx.frozen_format(frame_all)

    def download(first_day, last_label, countries=None):
        calls.append((first_day, last_label))
        t = stored["target_time"]
        sel = stored[(t >= f"{first_day}T00:00Z") & (t <= last_label.strftime(obs_freeze.TIME_FORMAT))]
        return sel.reset_index(drop=True), {"errors": [], "urls": 12, "files": 12, "seconds": 1, "countries": {}}
    return download


class Window(unittest.TestCase):
    """The contender window assembled from frozen days plus the tail equals the old lock-time download."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.all = fx.all_hours(D, dt.datetime.combine(D, dt.time(0)))          # old lock: hours up to D 00:00
        self.smap = capture_eea.load_station_map()
        self.past = [fx.slot_table(d) for d in contender.history_days(D)]
        self.today = fx.slot_table(D)
        t = self.all["target_time"]
        self.old = self.all[t.dt.hour.isin([0, 16])].reset_index(drop=True)      # what the old lock kept
        stored = fx.frozen_format(self.all)
        frames = []
        for day in obs_freeze.daterange(D - dt.timedelta(days=33), D - dt.timedelta(days=3)):
            p = obs_freeze.write_table(obs_freeze.day_rows(stored, day), self.tmp / obs_freeze.data_name(day))
            frames.append(obs_freeze.read_table(p))
        tail = obs_freeze.write_table(obs_freeze.tail_rows(stored, D), self.tmp / obs_freeze.tail_name(D))
        self.tail = obs_freeze.read_table(tail)
        self.new = pd.concat(frames + [self.tail], ignore_index=True)

    def test_window_equals_old_observations_used(self):
        def keys(df):
            t = pd.to_datetime(df["target_time"], utc=True)
            return df.assign(target_time=t).set_index(["station_id", "pollutant", "target_time"])["obs"].sort_index()
        horizon = pd.Timestamp(D - dt.timedelta(days=1), tz="UTC")                  # D-1 00:00, newest value any slot uses
        old, new = keys(self.old), keys(self.new[self.new["target_time"].str[11:13].isin(["00", "16"])])
        old_in = old[old.index.get_level_values("target_time") <= horizon]
        pd.testing.assert_series_equal(old_in, new, check_exact=True)
        # the only rows of the old file that the new input lacks are D-1 16:00 and D 00:00, which no window uses
        extra = old[old.index.get_level_values("target_time") > horizon]
        self.assertEqual(sorted(set(extra.index.get_level_values("target_time"))),
                         [pd.Timestamp(D - dt.timedelta(days=1), tz="UTC") + pd.Timedelta(hours=16), pd.Timestamp(D, tz="UTC")])
        # the tail holds exactly the contender's inputs beyond D-3
        self.assertEqual(sorted(set(self.tail["target_time"])),
                         ["2026-11-19T00:00Z", "2026-11-19T16:00Z", "2026-11-20T00:00Z"])

    def test_contender_output_equal_for_all_four_slots(self):
        fc = {}
        for name, obs in (("old", self.old), ("new", self.new)):
            hist = contender.build_history(self.past, obs, self.smap)
            fc[name] = contender.forecast(D, self.today, hist, self.smap)
        self.assertEqual(sorted(fc["old"]["slot"].unique()), ["A", "B", "C", "D"])
        counts = fc["old"].groupby("slot")["contender_ugm3"].count()
        self.assertTrue((counts > 0).all(), counts)
        for slot in "ABCD":
            a = fc["old"][fc["old"]["slot"] == slot].reset_index(drop=True)
            b = fc["new"][fc["new"]["slot"] == slot].reset_index(drop=True)
            pd.testing.assert_frame_equal(a, b, check_exact=True)


class Freeze(unittest.TestCase):
    def setUp(self):
        self.s3, self.out, self.calls = fake_s3.FakeS3(), Path(tempfile.mkdtemp()), []
        self.all = fx.all_hours(dt.date(2026, 12, 10), dt.datetime(2026, 12, 10), days_back=75)
        self.download = downloader(self.all, self.calls)
        p = mock.patch.object(obs_freeze, "mapped_points", return_value=NPOINTS)
        p.start()
        self.addCleanup(p.stop)

    def run_day(self, issue, hour=8, bootstrap=False, download=None):
        now = dt.datetime(issue.year, issue.month, issue.day, hour, 0, tzinfo=UTC)
        return obs_freeze.run(self.s3, "b", issue, self.out, True, now, bootstrap=bootstrap,
                              download_fn=download or self.download)

    def side(self, day):
        return json.loads(self.s3.objects[("b", f"dryrun/observations/{day:%Y/%m/%d}/manifest_observations_{day}.json")])

    def test_not_bootstrapped_does_nothing(self):
        report, rc = self.run_day(dt.date(2026, 11, 22))
        self.assertEqual(rc, 0)
        self.assertIn("not bootstrapped", report["status"])
        self.assertEqual((self.calls, self.s3.keys()), ([], []))

    def test_bootstrap_then_daily_freeze_is_idempotent_and_catches_up(self):
        b = dt.date(2026, 11, 22)
        report, rc = self.run_day(b, bootstrap=True)
        self.assertEqual((rc, len(report["days"]), len(self.calls)), (0, 33, 1))
        self.assertEqual(sorted(report["days"])[0], "2026-10-17")
        self.assertEqual(sorted(report["days"])[-1], "2026-11-18")
        side = self.side(dt.date(2026, 11, 18))
        self.assertTrue(side["backfilled"])
        self.assertEqual(side["frozen_utc"], "2026-11-22T08:00:00+00:00")
        self.assertIn("2026-10-17", report["days"])

        # day B: freezes B-3 (19 Nov), 57 h after its last hour (23:00) at 08:00; leaves the tail
        report, rc = self.run_day(b)
        self.assertEqual((rc, list(report["days"])), (0, ["2026-11-19"]))
        side = self.side(dt.date(2026, 11, 19))
        self.assertEqual((side["age_hours"], side["backfilled"], side["catch_up"]), (57.0, False, False))
        self.assertEqual(hashlib.sha256(self.s3.objects[("b", "dryrun/observations/2026/11/19/observations_2026-11-19.csv.gz")]).hexdigest(),
                         side["sha256"])
        tail = obs_freeze.read_table(self.out / obs_freeze.tail_name(b))
        self.assertEqual(sorted(set(tail["target_time"])), ["2026-11-20T00:00Z", "2026-11-20T16:00Z", "2026-11-21T00:00Z"])

        # a second run on the same day: nothing to freeze, no download, nothing written
        n_calls, n_puts = len(self.calls), self.s3.puts
        report, rc = self.run_day(b, hour=9)
        self.assertEqual((rc, report["status"], len(self.calls), self.s3.puts), (0, "nothing to freeze", n_calls, n_puts))

        # runs of 23 and 24 Nov failed; on 25 Nov the missing days are frozen in date order in one download
        n_calls = len(self.calls)
        report, rc = self.run_day(dt.date(2026, 11, 25))
        self.assertEqual((rc, list(report["days"]), len(self.calls)), (0, ["2026-11-20", "2026-11-21", "2026-11-22"], n_calls + 1))
        self.assertEqual(self.calls[-1][0], dt.date(2026, 11, 20))
        flags = [(self.side(dt.date(2026, 11, d))["catch_up"], self.side(dt.date(2026, 11, d))["age_hours"]) for d in (20, 21, 22)]
        self.assertEqual(flags, [(True, 105.0), (True, 81.0), (False, 57.0)])

    def test_day_with_failed_files_is_not_frozen(self):
        def bad(first_day, last_label, countries=None):
            table, log = self.download(first_day, last_label)
            return table, dict(log, errors=["DE file x: timeout"])
        self.run_day(dt.date(2026, 11, 22), bootstrap=True)
        before = self.s3.keys()
        report, rc = self.run_day(dt.date(2026, 11, 23), download=bad)
        self.assertEqual(rc, 1)
        self.assertEqual(report["days"]["2026-11-20"]["status"], "not frozen")
        self.assertEqual(self.s3.keys(), before)




if __name__ == "__main__":
    unittest.main()
