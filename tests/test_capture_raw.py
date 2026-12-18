import datetime as dt
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from eaqf import capture_raw, lock_day

ARCHIVE_REPO = Path(__file__).resolve().parents[2] / "archive"      # the aqforecasts-archive working copy, if present
D = dt.date(2026, 11, 20)


def grid_dataset():
    import xarray as xr
    lat = np.round(np.arange(44.0, 50.0001, 0.1), 2)
    lon = np.round(np.arange(5.0, 15.0001, 0.1), 2)
    leads = np.array([16.0, 24.0, 40.0, 48.0])
    yy, xx = np.meshgrid(lat, lon, indexing="ij")
    data = {}
    for k, (nc, _) in enumerate(capture_raw.VARIABLES.values()):
        f = np.stack([10 + k + np.sin(yy * (1 + i)) * 5 + np.cos(xx * 0.7) * 3 + (yy - 47) * xx * 0.1 for i in range(len(leads))])
        data[nc] = (("time", "level", "latitude", "longitude"), f[:, None].astype("float32"))
    ds = xr.Dataset(data, coords={"time": ("time", leads, {"units": "hours"}), "level": [0.0], "latitude": lat, "longitude": lon})
    return ds


def stations():
    s = capture_raw.load_stations()
    s = s[s.latitude.between(43.9, 50.1) & s.longitude.between(4.9, 15.1)]
    return s.head(250).reset_index(drop=True)


class CaptureRaw(unittest.TestCase):
    def test_request_is_the_archive_request_for_four_pollutants_and_leads(self):
        r = capture_raw.build_request(D)
        self.assertEqual(r["leadtime_hour"], ["16", "24", "40", "48"])
        self.assertEqual(len(r["variable"]), 4)
        self.assertEqual((r["model"], r["type"], r["time"], r["date"]), (["ensemble"], ["forecast"], ["00:00"], [f"{D}/{D}"]))

    def test_vendored_station_table_matches_the_archive(self):
        src = ARCHIVE_REPO / "data" / "stations_v1.csv"
        if not src.exists():
            self.skipTest("archive working copy not present")
        self.assertEqual(src.read_bytes(), capture_raw.STATIONS.read_bytes())

    @unittest.skipUnless((ARCHIVE_REPO / "arch" / "cams_europe.py").exists(), "archive working copy not present")
    def test_raw_equals_the_archive_extraction(self):
        sys.path.insert(0, str(ARCHIVE_REPO))
        try:
            from arch import cams_europe
        finally:
            sys.path.pop(0)
        ds, st = grid_dataset(), stations()
        ours = capture_raw.raw_table(ds, st, D)
        arch = cams_europe.extract(ds, st, D, "2026-11-20T00:00:00+00:00")
        arch = pd.DataFrame({"cams_station_id": arch.station_key.str.removeprefix("EEA:"), "pollutant": arch.variable,
                             "lead": arch.lead_hour.astype(int), "raw_mean_arch": arch.raw40_mean})
        m = ours.merge(arch, on=["cams_station_id", "pollutant", "lead"], how="outer", indicator=True)
        self.assertTrue((m._merge == "both").all(), m._merge.value_counts().to_dict())
        self.assertEqual(float(np.abs(m.raw_mean - m.raw_mean_arch).max()), 0.0)
        self.assertGreater(len(m), 1000)


class RawToday(unittest.TestCase):
    """lock_day.raw_today: the RAW of issue day D, with the grid request replaced by a local grid file."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_too_late_is_skipped_without_a_request(self):
        with mock.patch.object(capture_raw, "retrieve_grid") as req:
            t, r = lock_day.raw_today(D, self.out, dt.datetime(2026, 11, 20, 13, 30, tzinfo=dt.timezone.utc))
        req.assert_not_called()
        self.assertEqual((t, r["status"]), (None, "skipped"))

    def test_a_failed_request_is_reported(self):
        with mock.patch.object(capture_raw, "retrieve_grid", side_effect=RuntimeError("ADS queue")):
            t, r = lock_day.raw_today(D, self.out, dt.datetime(2026, 11, 20, 9, 0, tzinfo=dt.timezone.utc))
        self.assertEqual((t, r["status"], r["error"]), (None, "failed", "ADS queue"))

    def test_locked_file_round_trips_the_float32_values(self):
        ds, st = grid_dataset(), stations()
        table = capture_raw.raw_table(ds, st, D)
        back = capture_raw.read_raw40(capture_raw.write_raw40(table, self.out / "r.csv.gz"))
        for c in ("raw_mean", "raw_max", "raw_std"):
            self.assertEqual(back[c].dtype, np.float32)
            np.testing.assert_array_equal(back[c].to_numpy(), table[c].to_numpy())
        self.assertEqual(capture_raw.missing_cells(back), [])
        self.assertEqual(capture_raw.missing_cells(back[back.pollutant != "pm25"]), [f"pm25/{h}" for h in capture_raw.LEADS])


if __name__ == "__main__":
    unittest.main()
