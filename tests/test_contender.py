import datetime as dt
import unittest

import numpy as np
import pandas as pd

from eaqf import contender

D = dt.date(2026, 11, 15)
LEADS = {"A": 16, "C": 24, "B": 40, "D": 48}
MAP = pd.DataFrame({"station_id": ["SPO-1", "SPO-2", "SPO-9"], "pollutant": ["no2"] * 3,
                    "cams_station_id": ["XX0001A", "XX0002A", "XX0009A"]})


def slots(day, value, stations=("XX0001A", "XX0002A")):
    rows = []
    for st in stations:
        for variant in ("mos", "raw"):
            for slot, lead in LEADS.items():
                vt = pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=lead)
                rows.append(dict(run_date=str(day), station_id=st, country="XX", pollutant="NO2", variant=variant,
                                 slot=slot, valid_time_utc=vt.strftime("%Y-%m-%dT%H:%MZ"), value_ugm3=value))
    return pd.DataFrame(rows)


def observations(value, days=40, station="SPO-1"):
    times = [pd.Timestamp(D, tz="UTC") - pd.Timedelta(days=k) + pd.Timedelta(hours=h)
             for k in range(-1, days) for h in (0, 16)]
    return pd.DataFrame({"station_id": station, "pollutant": "no2", "target_time": times, "obs": value})


class Contender(unittest.TestCase):
    def setUp(self):
        self.past = [slots(d, 10.0) for d in contender.history_days(D)]
        self.hist = contender.build_history(self.past, observations(13.0), MAP)
        self.out = contender.forecast(D, slots(D, 20.0), self.hist, MAP)

    def test_history_days(self):
        days = contender.history_days(D)
        self.assertEqual((days[0], days[-1], len(days)), (dt.date(2026, 10, 14), dt.date(2026, 11, 14), 32))

    def test_constant_bias(self):
        a = self.out[self.out.station_id == "SPO-1"]
        self.assertEqual(len(a), 4)
        self.assertTrue(np.allclose(a.correction_ugm3, 3.0))
        self.assertTrue(np.allclose(a.contender_ugm3, 23.0))
        # every window holds exactly 30 daily records, from the 32 issue days kept
        self.assertEqual(set(a.n_window), {30})

    def test_no_history_means_no_forecast(self):
        b = self.out[self.out.station_id == "SPO-2"]
        self.assertEqual(len(b), 4)
        self.assertTrue((b.n_window == 0).all())
        self.assertTrue(b.contender_ugm3.isna().all())
        self.assertTrue(b.cams_mos_ugm3.notna().all())

    def test_unmapped_and_missing(self):
        self.assertNotIn("SPO-9", set(self.out.station_id))
        today = slots(D, 20.0)
        today.loc[(today.station_id == "XX0001A") & (today.variant == "mos") & (today.slot == "A"), "value_ugm3"] = np.nan
        out = contender.forecast(D, today, self.hist, MAP)
        self.assertEqual(len(out[out.station_id == "SPO-1"]), 3)

    def test_latency(self):
        # an observation newer than t - 48 h must not enter: change the newest ones only
        obs = observations(13.0)
        recent = obs.target_time >= pd.Timestamp(D, tz="UTC") - pd.Timedelta(hours=8)
        obs.loc[recent, "obs"] = 1000.0
        out = contender.forecast(D, slots(D, 20.0), contender.build_history(self.past, obs, MAP), MAP)
        a = out[out.station_id == "SPO-1"].set_index("slot")
        self.assertAlmostEqual(a.loc["A", "correction_ugm3"], 3.0)
        self.assertAlmostEqual(a.loc["D", "correction_ugm3"], 3.0)   # window ends before D 00 UTC

    def test_empty_inputs(self):
        h = contender.build_history([], observations(1.0), MAP)
        out = contender.forecast(D, slots(D, 20.0), h, MAP)
        self.assertTrue(out.contender_ugm3.isna().all())
        self.assertEqual(list(out.columns), contender.COLUMNS)

    def test_slot_table(self):
        full = slots(D, 1.0)
        extra = full.iloc[:1].assign(slot=None)
        full = pd.concat([full.assign(lead_time_hour=0), extra.assign(lead_time_hour=1)])
        self.assertEqual(len(contender.slot_table(full)), 16)



class TimeKeys(unittest.TestCase):
    """contender._mos and correctors no longer use Series.values on tz-aware times (pandas 3.1 deprecation). The 30d-RBC
    file on the shared fixtures must stay byte-identical to the one written by the previous code (commit 0ae3f58,
    pandas 3.1.2: SHA-256 below). The stored dry-run locks of 23 Nov - 6 Dec 2026 were also reproduced byte for byte
    (analysis/reproduce_locks.py)."""
    EXPECTED = "042aab76c008b01460e6a730253bae76ff90584dbe014d04fccd91c5a3771984"

    def test_30d_rbc_file_unchanged(self):
        import hashlib
        import tempfile
        from pathlib import Path
        import obs_fixtures as fx
        day = dt.date(2026, 11, 21)
        past = [fx.slot_table(day - dt.timedelta(days=k)) for k in range(32, 0, -1)]
        obs = fx.frozen_format(fx.all_hours(day, dt.datetime.combine(day, dt.time(0))))
        smap = fx.stations()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "c.csv"
            contender.write(contender.forecast(day, fx.slot_table(day), contender.build_history(past, obs, smap), smap), p)
            self.assertGreater(pd.read_csv(p).contender_ugm3.notna().sum(), 0)
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), self.EXPECTED)
        self.assertEqual(str(contender._mos(fx.slot_table(day))["target_time"].dtype), "datetime64[ns, UTC]")


if __name__ == "__main__":
    unittest.main()
