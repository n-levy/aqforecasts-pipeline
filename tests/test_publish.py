import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import fake_s3
import test_score as ts
from eaqf import board, publish, score


class CountryCounts(unittest.TestCase):
    def test_counts_only_scored_cells_and_complete_rows(self):
        T = ts.T16
        stamp = "2026-11-16T16:00Z"
        a, b = dt.date(2026, 11, 16), dt.date(2026, 11, 15)
        fc_a = ts.contender_table(a, "A", stamp)
        fc_a.loc[:4, "cams_station_id"] = [f"YY{i:04d}A" for i in range(5)]   # 5 points in country YY
        fc_a.loc[5, "contender_ugm3"] = None                                  # no contender: not compared
        fc_b = ts.contender_table(b, "B", stamp, n=10)                         # 10 points: below the 30 floor
        paired = score.paired_table(T, ts.obs_table(T), {a: fc_a, b: fc_b}, {a: None, b: None})
        cells = score.cell_scores(T, paired)
        got = score.country_counts(paired, cells)
        self.assertEqual(list(got.columns), score.COUNT_COLUMNS)
        self.assertEqual(set(got["slot"]), {"A"})                              # slot B was below the floor
        self.assertEqual(dict(zip(got["country"], got["sampling_points"])), {"XX": 34, "YY": 5})

    def test_board_summary_takes_larger_slot_and_adds_pollutants(self):
        c = pd.DataFrame({"target_time_utc": ["t"] * 4, "country": ["XX"] * 4,
                          "pollutant": ["no2", "no2", "o3", "o3"], "slot": ["A", "B", "A", "B"],
                          "sampling_points": [10, 12, 7, 5]})
        self.assertEqual(board.country_summary(c), [{"target_time_utc": "t", "country": "XX", "sampling_points": 19}])
        self.assertEqual(board.country_summary(None), [])


class Publish(unittest.TestCase):
    def setUp(self):
        self.s3 = fake_s3.FakeS3()
        self.repo = Path(tempfile.mkdtemp()) / "records"
        self.repo.mkdir()
        self.today = dt.date(2026, 11, 23)
        for key in ("dryrun/locked/2026/11/23/manifest_2026-11-23.json",
                    "dryrun/locked/2026/11/23/manifest_2026-11-23.json.ots",
                    "dryrun/locked/2026/11/23/contender_30d_rbc_2026-11-23.csv",
                    "dryrun/locked/2026/11/23/observations_tail_2026-11-23.csv.gz",
                    "dryrun/scores/2026/11/20/scores_2026-11-20T16.csv",
                    "dryrun/scores/2026/11/20/counts_2026-11-20T16.csv",
                    "dryrun/scores/2026/11/20/paired_2026-11-20T16.csv",
                    "dryrun/scores/2026/11/20/manifest_scores_2026-11-20T16.json",
                    "dryrun/board/board.json",
                    "locked/2026/11/23/manifest_2026-11-23.json",
                    "dryrun/locked/2026/10/01/manifest_2026-10-01.json"):
            self.s3.put_bytes("b", key, key.encode())

    def test_publishes_only_records_of_the_mode_and_recent_days(self):
        r = publish.sync(self.s3, "b", self.repo, True, self.today)
        self.assertEqual(sorted(r["added"]), sorted([
            "README.md",
            "dryrun/locked/2026/11/23/manifest_2026-11-23.json",
            "dryrun/locked/2026/11/23/manifest_2026-11-23.json.ots",
            "dryrun/scores/2026/11/20/scores_2026-11-20T16.csv",
            "dryrun/scores/2026/11/20/counts_2026-11-20T16.csv",
            "dryrun/scores/2026/11/20/manifest_scores_2026-11-20T16.json"]))
        self.assertEqual(r["board"], "dryrun/board/board.json")
        self.assertTrue((self.repo / "dryrun/board/board.json").exists())
        # forecasts, the observation tail and the paired tables (EEA values) are never published
        self.assertFalse(list(self.repo.rglob("paired_*")) + list(self.repo.rglob("contender_*"))
                         + list(self.repo.rglob("observations_*")))

    def test_write_once_second_run_adds_nothing_and_reports_a_changed_object(self):
        publish.sync(self.s3, "b", self.repo, True, self.today)
        r = publish.sync(self.s3, "b", self.repo, True, self.today)
        self.assertEqual((r["added"], r["conflicts"]), ([], []))
        self.assertEqual(r["unchanged"], 5)
        key = "dryrun/scores/2026/11/20/scores_2026-11-20T16.csv"
        self.s3.put_bytes("b", key, b"changed")
        r = publish.sync(self.s3, "b", self.repo, True, self.today)
        self.assertEqual(r["conflicts"], [key])
        self.assertEqual((self.repo / key).read_bytes(), key.encode())      # the published copy is kept

    def test_live_mode_ignores_dryrun(self):
        r = publish.sync(self.s3, "b", self.repo, False, self.today)
        self.assertEqual(sorted(r["added"]), ["README.md", "locked/2026/11/23/manifest_2026-11-23.json"])
        self.assertIsNone(r["board"])


if __name__ == "__main__":
    unittest.main()
