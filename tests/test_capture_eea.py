import datetime as dt
import unittest

import pandas as pd

from eaqf import capture_eea as ce


def raw_rows():
    base = dict(Pollutant=8, Unit="ug.m-3", AggType="hour", Validity=1, Verification=3)
    def row(sp, end, value, **kw):
        end = pd.Timestamp(end, tz="UTC")
        r = dict(base, Samplingpoint=sp, Start=end - pd.Timedelta(hours=1), End=end, Value=value)
        r.update(kw)
        return r
    return pd.DataFrame([
        row("LU/SPO-A", "2026-11-10 16:00", 10.0),
        row("LU/SPO-A", "2026-11-10 16:00", 14.0),            # duplicate record: averaged
        row("LU/SPO-A", "2026-11-10 17:00", -999.0),          # sentinel
        row("LU/SPO-A", "2026-11-10 18:00", 12.0, Validity=-1),
        row("LU/SPO-A", "2026-11-10 19:00", 12.0, Unit="mg.m-3"),
        row("LU/SPO-A", "2026-11-10 20:00", 2000.0),          # above hard maximum
        row("LU/SPO-A", "2026-11-10 21:00", -5.0),            # below minimum
        row("LU/SPO-A", "2026-11-10 22:00", -1.0),            # small negative: kept
        row("LU/SPO-A", "2026-11-11 00:00", 9.0, Start=pd.Timestamp("2026-11-10 00:00", tz="UTC")),  # daily value
        row("LU/SPO-B", "2026-11-10 16:00", 30.0, Pollutant=7),
        row("LU/SPO-C", "2026-11-10 16:00", 30.0, Pollutant=1),   # SO2: not scored
        row("SPO-NOPREFIX", "2026-11-10 16:00", 5.0),
    ])


class Normalise(unittest.TestCase):
    def test_rules(self):
        out = ce.normalise(raw_rows())
        a = out[out.station_id == "SPO-A"].set_index("target_time")
        self.assertEqual(len(a), 2)
        self.assertAlmostEqual(a.loc[pd.Timestamp("2026-11-10 16:00", tz="UTC"), "obs"], 12.0)
        self.assertEqual(a.loc[pd.Timestamp("2026-11-10 16:00", tz="UTC"), "n_records"], 2)
        self.assertAlmostEqual(a.loc[pd.Timestamp("2026-11-10 22:00", tz="UTC"), "obs"], -1.0)
        self.assertEqual(set(out.pollutant), {"no2", "o3"})
        self.assertIn("SPO-NOPREFIX", set(out.station_id))
        self.assertEqual(list(out.columns), ce.COLUMNS)

    def test_window(self):
        out = ce.normalise(raw_rows(), start=dt.datetime(2026, 11, 10, 17), end=dt.datetime(2026, 11, 10, 23))
        self.assertEqual(len(out), 1)

    def test_empty(self):
        self.assertEqual(len(ce.normalise(pd.DataFrame())), 0)


class Mapping(unittest.TestCase):
    def test_attach(self):
        m = pd.DataFrame({"station_id": ["SPO-A", "SPO-B"], "pollutant": ["no2", "no2"],
                          "cams_station_id": ["LU0001A", "LU0002A"]})
        out = ce.attach_cams_station(ce.normalise(raw_rows()), m)
        self.assertEqual(set(out.station_id), {"SPO-A"})     # SPO-B is mapped for no2 only
        self.assertEqual(set(out.cams_station_id), {"LU0001A"})

    def test_frozen_map(self):
        m = ce.load_station_map()
        self.assertFalse(m.duplicated(["station_id", "pollutant"]).any())
        self.assertEqual(set(m.pollutant), {"no2", "o3", "pm10", "pm25"})
        self.assertTrue(m.cams_station_id.notna().all())


class Request(unittest.TestCase):
    def test_request_and_urls(self):
        r = ce.build_request(["LU"], dt.datetime(2026, 11, 10), dt.datetime(2026, 11, 12, 23))
        self.assertEqual(r["dataset"], 1)
        self.assertEqual(r["dateTimeStart"], "2026-11-10T00:00:00Z")
        self.assertEqual(r["aggregationType"], "hour")
        self.assertEqual(ce.parse_url_list("ParquetFileUrl\r\nhttps://x/a.parquet\r\n\r\nhttps://x/b.parquet\n"),
                         ["https://x/a.parquet", "https://x/b.parquet"])

    def test_summary(self):
        obs = ce.normalise(raw_rows())
        s = ce.summarise(obs, obs.iloc[:0], now=dt.datetime(2026, 11, 11, 4, tzinfo=dt.timezone.utc))
        self.assertEqual(s["by_pollutant"]["no2"]["sampling_points"], 2)
        self.assertEqual(s["by_pollutant"]["o3"]["median_delay_hours"], 12.0)


if __name__ == "__main__":
    unittest.main()
