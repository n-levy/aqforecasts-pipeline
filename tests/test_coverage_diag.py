import datetime as dt
import unittest

import pandas as pd

from eaqf import coverage_diag as cd


def slots(values):
    rows = []
    for st, (cc, v) in values.items():
        for slot in "ABCD":
            rows.append(dict(station_id=st, country=cc, pollutant="NO2", variant="mos", slot=slot, value_ugm3=v))
            rows.append(dict(station_id=st, country=cc, pollutant="NO2", variant="raw", slot=slot, value_ugm3=1.0))
    return pd.DataFrame(rows)


class Coverage(unittest.TestCase):
    def test_transitions(self):
        ref = slots({"S1": ("DE", 1.0), "S2": ("DE", 1.0), "S3": ("FR", 1.0), "S4": ("FR", None)})
        tgt = slots({"S1": ("DE", 1.0), "S2": ("DE", None), "S3": ("FR", None), "S4": ("FR", 1.0)})
        times = pd.date_range("2026-11-13", periods=6, freq="12h", tz="UTC")
        obs = pd.DataFrame({"cams_station_id": ["S1"] * 6 + ["S2"] * 6, "pollutant": "no2", "target_time": list(times) * 2})
        t = cd.transitions(ref, tgt, obs, dt.date(2026, 11, 16))
        p = t["by_pollutant"]["NO2"]
        self.assertEqual((p["had_mos_on_reference_day"], p["kept"], p["lost"]), (3, 1, 2))
        self.assertEqual(p["kept_share_with_any_obs"], 1.0)
        self.assertEqual(p["lost_share_with_any_obs"], 0.5)
        self.assertEqual(t["lost_by_country"]["DE"], {"lost": 1, "of": 2, "share_with_any_obs": 1.0})
        self.assertEqual(cd.mos_by_country(ref), {"DE": {"NO2": 1.0}, "FR": {"NO2": 0.5}})


if __name__ == "__main__":
    unittest.main()
