import datetime as dt
import json
import unittest

import numpy as np
import pandas as pd

from eaqf import board, score


def scores(start, days, r_by_cell, n=100):
    rows = []
    for i in range(days):
        d = start + dt.timedelta(days=i)
        for cell in board.CELLS:
            p, s = cell.split("_")
            r = r_by_cell(cell, i)
            mse_b = 100.0
            mse_k = mse_b * (1 - r) / (1 + r)
            rows.append(dict(target_time_utc="", target_date=str(d), issue_date="", pollutant=p, slot=s, status="scored",
                             n=n, n_benchmark_and_obs=n + 5, mse_b=mse_b, mse_k=mse_k, mae_b=8.0, mae_k=7.0,
                             win_share=0.6, r_mse=r, r_mae=0.05, n_raw=n, mse_raw=150.0, mae_raw=10.0))
    return pd.DataFrame(rows)[score.SCORE_COLUMNS]


MON = dt.date(2026, 11, 16)


class Weeks(unittest.TestCase):
    def test_last_complete_week(self):
        # Sunday 22 Nov 16 UTC is 48 h old at Tuesday 16:00; the run gets one more hour
        self.assertEqual(board.last_complete_week_end(dt.datetime(2026, 11, 24, 16, 59)), dt.date(2026, 11, 15))
        self.assertEqual(board.last_complete_week_end(dt.datetime(2026, 11, 24, 17, 0)), dt.date(2026, 11, 22))
        self.assertEqual(board.last_complete_week_end(dt.datetime(2026, 11, 30, 12, 0)), dt.date(2026, 11, 22))


class Board(unittest.TestCase):
    def test_incomplete_week_not_used(self):
        s = scores(MON, 10, lambda c, i: 0.05)
        b = board.compute(s, dt.datetime(2026, 11, 26, 12))
        self.assertEqual(b["aggregate"]["weeks"], 1)
        self.assertEqual(b["aggregate"]["series"][0]["week_start"], "2026-11-16")
        self.assertEqual(b["aggregate"]["series"][0]["cells"], 16)
        self.assertEqual(b["cells"]["no2_A"]["days_scored"], 10)       # descriptive figures use every scored day
        self.assertAlmostEqual(b["aggregate"]["mean"], 0.05)
        json.dumps(b)

    def test_steady_advantage_reaches_threshold_and_null_does_not(self):
        rng = np.random.default_rng(1)
        noise = rng.normal(0, 0.05, size=(16, 420))
        good = board.compute(scores(MON, 420, lambda c, i: 0.06 + noise[board.CELLS.index(c), i]), dt.datetime(2028, 2, 1))
        null = board.compute(scores(MON, 420, lambda c, i: noise[board.CELLS.index(c), i]), dt.datetime(2028, 2, 1))
        self.assertEqual(good["aggregate"]["weeks"], 60)
        self.assertTrue(good["label_verified_improvement"])
        self.assertGreater(good["aggregate"]["lower"], 0)
        self.assertFalse(null["label_verified_improvement"])
        self.assertLess(null["aggregate"]["lower"], 0)
        self.assertGreater(null["aggregate"]["upper"], 0)
        self.assertGreater(sum(c["e_bh_discovery"] for c in good["cells"].values()), 8)
        self.assertEqual(sum(c["e_bh_discovery"] for c in null["cells"].values()), 0)

    def test_clip_and_min_days(self):
        def r(cell, i):
            return 0.9
        s = scores(MON, 14, r)
        s = s[~((s.pollutant == "o3") & (pd.to_datetime(s.target_date) < pd.Timestamp("2026-11-20")))]  # o3: 3 days in week 1
        b = board.compute(s, dt.datetime(2026, 12, 5))
        self.assertAlmostEqual(b["aggregate"]["series"][0]["x"], 0.15)
        self.assertEqual(b["aggregate"]["series"][0]["cells"], 12)
        self.assertEqual(b["aggregate"]["series"][1]["cells"], 16)
        self.assertEqual(b["cells"]["o3_A"]["sequence"]["weeks"], 1)

    def test_empty(self):
        b = board.compute(pd.DataFrame(columns=score.SCORE_COLUMNS), dt.datetime(2026, 11, 26))
        self.assertEqual(b["aggregate"]["weeks"], 0)
        self.assertFalse(b["label_verified_improvement"])
        self.assertEqual(b["daily"]["date"], [])

    def test_daily_rows_for_the_period_explorer(self):
        s = scores(MON, 3, lambda c, i: 0.1)
        s.loc[(s["pollutant"] == "o3") & (s["slot"] == "A"), "status"] = "below floor"
        d = board.compute(s, dt.datetime(2026, 11, 26))["daily"]
        self.assertEqual(len(d["date"]), 3 * 15)                     # one cell below floor on every day
        self.assertNotIn("o3_A", d["cell"])
        self.assertEqual({len(v) for v in d.values()}, {45})
        self.assertEqual((d["rmse_b"][0], d["r"][0]), (10.0, 0.1))
        json.dumps(d)                                                # serialisable


if __name__ == "__main__":
    unittest.main()


class Locks(unittest.TestCase):
    def test_lock_summary(self):
        utc = dt.timezone.utc
        locks = {dt.date(2026, 11, 14): dt.datetime(2026, 11, 15, 14, 44, tzinfo=utc),
                 dt.date(2026, 11, 16): dt.datetime(2026, 11, 16, 18, 35, tzinfo=utc),
                 dt.date(2026, 11, 18): dt.datetime(2026, 11, 18, 7, 20, tzinfo=utc),
                 dt.date(2026, 11, 19): dt.datetime(2026, 11, 19, 7, 15, tzinfo=utc)}
        s = board.lock_summary(locks, dt.date(2026, 11, 20))
        self.assertEqual((s["on_time"], s["late"], s["missing"], s["on_time_streak"]), (2, 2, 2, 2))
        self.assertEqual(s["days"][-1]["issue_date"], "2026-11-19")      # today not yet counted as missing
        self.assertEqual(board.lock_summary({}, dt.date(2026, 11, 20))["on_time_streak"], 0)

    def test_lock_summary_partial_day(self):
        utc = dt.timezone.utc
        locks = {dt.date(2026, 11, 19): dt.datetime(2026, 11, 19, 12, 33, tzinfo=utc),
                 dt.date(2026, 11, 20): dt.datetime(2026, 11, 20, 13, 10, tzinfo=utc)}
        s = board.lock_summary(locks, dt.date(2026, 11, 21), partial={dt.date(2026, 11, 20)})
        self.assertEqual((s["on_time"], s["late"], s["missing"], s["partial"]), (2, 0, 0, 1))
        self.assertEqual([r["partial"] for r in s["days"]], [False, True])
