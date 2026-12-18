import datetime as dt
import unittest

import numpy as np
import pandas as pd

from eaqf import score

T16 = dt.datetime(2026, 11, 16, 16)
T00 = dt.datetime(2026, 11, 16, 0)


def contender_table(issue, slot, stamp, n=40, mos=10.0, k=11.0, pollutant="no2"):
    return pd.DataFrame({"issue_date": str(issue), "station_id": [f"SPO-{i}" for i in range(n)],
                         "cams_station_id": [f"XX{i:04d}A" for i in range(n)], "pollutant": pollutant, "slot": slot,
                         "target_time_utc": stamp, "cams_mos_ugm3": mos, "correction_ugm3": k - mos, "n_window": 30,
                         "contender_ugm3": k})


def slots_table(issue, slot, stamp, n=40, raw=14.0):
    return pd.DataFrame({"run_date": str(issue), "station_id": [f"XX{i:04d}A" for i in range(n)], "country": "XX",
                         "pollutant": "NO2", "variant": "raw", "slot": slot, "valid_time_utc": stamp, "value_ugm3": raw})


def obs_table(target, n=40, value=12.0):
    return pd.DataFrame({"station_id": [f"SPO-{i}" for i in range(n)], "pollutant": "no2",
                         "target_time": pd.Timestamp(target, tz="UTC"), "obs": value})


class Timing(unittest.TestCase):
    def test_issue_dates(self):
        self.assertEqual(score.issue_dates(T16), {"A": dt.date(2026, 11, 16), "B": dt.date(2026, 11, 15)})
        self.assertEqual(score.issue_dates(T00), {"C": dt.date(2026, 11, 15), "D": dt.date(2026, 11, 14)})
        with self.assertRaises(ValueError):
            score.issue_dates(dt.datetime(2026, 11, 16, 12))

    def test_due(self):
        due = score.due_targets(dt.datetime(2026, 11, 18, 16, 20))
        self.assertEqual(due[-1], T16)
        self.assertEqual(due[-2], T00)
        self.assertNotIn(dt.datetime(2026, 11, 17, 0), due)
        self.assertEqual(len(due), 12)
        self.assertEqual(score.due_targets(dt.datetime(2026, 11, 18, 15, 59))[-1], T00)


class Scores(unittest.TestCase):
    def setUp(self):
        stamp = "2026-11-16T16:00Z"
        a, b = dt.date(2026, 11, 16), dt.date(2026, 11, 15)
        self.fc = {a: contender_table(a, "A", stamp), b: contender_table(b, "B", stamp, mos=16.0, k=15.0)}
        self.sl = {a: slots_table(a, "A", stamp), b: None}

    def test_scores(self):
        paired = score.paired_table(T16, obs_table(T16), self.fc, self.sl)
        self.assertEqual(len(paired), 80)
        cells = score.cell_scores(T16, paired).set_index(["pollutant", "slot"])
        self.assertEqual(len(cells), 8)
        a = cells.loc[("no2", "A")]
        self.assertEqual((a.status, a.n), ("scored", 40))
        self.assertAlmostEqual(a.mse_b, 4.0)
        self.assertAlmostEqual(a.mse_k, 1.0)
        self.assertAlmostEqual(a.r_mse, 0.6)
        self.assertAlmostEqual(a.mse_raw, 4.0)
        self.assertEqual(a.win_share, 1.0)
        b = cells.loc[("no2", "B")]
        self.assertAlmostEqual(b.r_mse, (16 - 9) / (16 + 9))
        self.assertEqual(b.n_raw, 0)
        self.assertEqual(cells.loc[("o3", "A")].status, "no locked forecast")

    def test_partial_lock_missing_slot_is_not_scored(self):
        stamp = "2026-11-16T00:00Z"
        c, d = dt.date(2026, 11, 15), dt.date(2026, 11, 14)
        fc = {c: contender_table(c, "C", stamp), d: contender_table(d, "D", stamp).iloc[:0]}   # slot D missing in the lock of 14 Nov
        paired = score.paired_table(T00, obs_table(T00), fc, {c: None, d: None})
        cells = score.cell_scores(T00, paired).set_index(["pollutant", "slot"])
        self.assertEqual(cells.loc[("no2", "C")].status, "scored")
        self.assertEqual(cells.loc[("no2", "D")].status, "no locked forecast")
        self.assertEqual(cells.loc[("no2", "D")].n, 0)

    def test_common_set_and_floor(self):
        fc = dict(self.fc)
        a = dt.date(2026, 11, 16)
        fc[a] = fc[a].copy()
        fc[a].loc[:14, "contender_ugm3"] = np.nan          # 15 sampling points without a contender forecast
        cells = score.cell_scores(T16, score.paired_table(T16, obs_table(T16), fc, self.sl)).set_index(["pollutant", "slot"])
        self.assertEqual(cells.loc[("no2", "A")].status, "below floor")
        self.assertEqual(cells.loc[("no2", "A")].n, 25)
        self.assertEqual(cells.loc[("no2", "A")].n_benchmark_and_obs, 40)
        self.assertTrue(np.isnan(cells.loc[("no2", "A")].r_mse))

    def test_other_hours_ignored_and_missing_issue(self):
        obs = pd.concat([obs_table(T16), obs_table(T00, value=99.0)])
        fc = {dt.date(2026, 11, 16): self.fc[dt.date(2026, 11, 16)], dt.date(2026, 11, 15): None}
        cells = score.cell_scores(T16, score.paired_table(T16, obs, fc, self.sl)).set_index(["pollutant", "slot"])
        self.assertAlmostEqual(cells.loc[("no2", "A")].mse_b, 4.0)
        self.assertEqual(cells.loc[("no2", "B")].status, "no locked forecast")


if __name__ == "__main__":
    unittest.main()
