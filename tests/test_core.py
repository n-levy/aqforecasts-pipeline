"""Run with:  python -m unittest discover -s tests   (from the pipeline folder)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from eaqf import capture_cams, confseq, correctors, locking, scoring  # noqa: E402


class ConfSeq(unittest.TestCase):
    def test_zeta(self):
        self.assertAlmostEqual(confseq._zeta(2.0), np.pi ** 2 / 6, places=6)

    def test_rejects_out_of_range(self):
        with self.assertRaises(ValueError):
            confseq.eb_confidence_sequence([0.0, 1.5], c=2.0, alpha=0.05, m=1.0)

    def _miscoverage(self, draw, true_mean, c, m, alpha=0.1, n=1500, reps=1500, seed=1):
        rng = np.random.default_rng(seed)
        misses = 0
        for _ in range(reps):
            x = draw(rng, n)
            _, lo, hi = confseq.eb_confidence_sequence(x, c=c, alpha=alpha, m=m)
            if np.any(lo > true_mean) or np.any(hi < true_mean):
                misses += 1
        return misses / reps

    def test_coverage_uniform(self):
        rate = self._miscoverage(lambda r, n: r.uniform(-0.2, 0.4, n), 0.1, c=2.0, m=1.0)
        self.assertLessEqual(rate, 0.1)

    def test_coverage_two_point_skewed(self):
        # mean 0: value 0.9 with prob 0.1, -0.1 with prob 0.9
        draw = lambda r, n: np.where(r.random(n) < 0.1, 0.9, -0.1)
        rate = self._miscoverage(draw, 0.0, c=2.0, m=0.5)
        self.assertLessEqual(rate, 0.1)

    def test_coverage_small_m(self):
        rate = self._miscoverage(lambda r, n: r.uniform(-1, 1, n), 0.0, c=2.0, m=0.05)
        self.assertLessEqual(rate, 0.1)

    def test_width_shrinks(self):
        x = np.random.default_rng(0).uniform(-0.1, 0.1, 5000)
        _, lo, hi = confseq.eb_confidence_sequence(x, c=2.0, alpha=0.05, m=1.0)
        self.assertLess(hi[-1] - lo[-1], hi[99] - lo[99])


class EProcess(unittest.TestCase):
    def _false_alarm(self, draw, c, alpha=0.1, n=1500, reps=1500, seed=7):
        rng = np.random.default_rng(seed)
        hits = sum(np.any(confseq.eprocess_improvement(draw(rng, n), c=c) >= 1 / alpha)
                   for _ in range(reps))
        return hits / reps

    def test_null_mean_zero(self):
        self.assertLessEqual(self._false_alarm(lambda r, n: r.uniform(-0.25, 0.25, n), c=0.5), 0.1)

    def test_null_skewed(self):
        draw = lambda r, n: np.where(r.random(n) < 0.1, 0.225, -0.025)   # mean 0
        self.assertLessEqual(self._false_alarm(draw, c=0.5), 0.1)

    def test_autocorrelated_days_need_blocks(self):
        # A series with zero long-run mean but persistent days is NOT under the weak
        # null (its conditional means wander), so daily use can cross the threshold.
        # Weekly block means restore control.  This documents why the live unit is a block.
        def draw(r, n, phi=0.75, sd=0.053):
            e = r.normal(0, sd * np.sqrt(1 - phi ** 2), n); x = np.zeros(n)
            for i in range(1, n):
                x[i] = phi * x[i - 1] + e[i]
            return x
        rng = np.random.default_rng(2); daily = weekly = 0; reps = 400
        for _ in range(reps):
            x = draw(rng, 1092)
            daily += confseq.eprocess_improvement(np.clip(x, -0.25, 0.25), c=0.5).max() >= 20
            w = x.reshape(-1, 7).mean(1)
            weekly += confseq.eprocess_improvement(np.clip(w, -0.15, 0.15), c=0.3).max() >= 20
        self.assertGreater(daily / reps, 0.10)
        self.assertLessEqual(weekly / reps, 0.05)

    def test_detects_positive_mean(self):
        x = np.random.default_rng(1).normal(0.06, 0.05, 400).clip(-0.25, 0.25)
        self.assertGreaterEqual(confseq.eprocess_improvement(x, c=0.5).max(), 20)

    def test_e_bh(self):
        e = np.array([1000.0, 50.0, 1.0, 0.2])          # K = 4, alpha = 0.05
        # thresholds K/(alpha k): 80, 40, 26.7, 20 -> k* = 2
        self.assertEqual(list(confseq.e_bh(e, 0.05)), [True, True, False, False])
        self.assertFalse(confseq.e_bh(np.array([30.0, 1.0, 1.0, 1.0]), 0.05).any())
        self.assertTrue(confseq.e_bh(np.full(4, 20.0), 0.05).all())


class Scoring(unittest.TestCase):
    def test_daily_losses_and_differential(self):
        df = pd.DataFrame({
            "day": ["d1", "d1", "d2", "d2"],
            "obs": [10.0, 20.0, 10.0, 20.0],
            "b": [12.0, 20.0, 10.0, 24.0],     # squared errors 4, 0 | 0, 16
            "k": [11.0, 21.0, 13.0, 20.0],     # squared errors 1, 1 | 9, 0
        })
        out = scoring.daily_losses(df, "b", "k", min_stations=1)
        self.assertEqual(list(out["mse_b"]), [2.0, 8.0])
        self.assertEqual(list(out["mse_k"]), [1.0, 4.5])
        r = scoring.normalised_differential(out["mse_b"], out["mse_k"])
        np.testing.assert_allclose(r, [1 / 3, 3.5 / 12.5])
        self.assertTrue(np.all(np.abs(r) <= 1))

    def test_min_stations(self):
        df = pd.DataFrame({"day": ["d1", "d2", "d2"], "obs": [1.0, 1, 1],
                           "b": [1.0, 2, 2], "k": [1.0, 1, 1]})
        self.assertEqual(list(scoring.daily_losses(df, "b", "k", min_stations=2).index), ["d2"])

    def test_default_floor_is_30(self):
        self.assertEqual(scoring.MIN_STATIONS_PER_DAY, 30)
        df = pd.DataFrame({"day": ["d1"] * 29 + ["d2"] * 30, "obs": 1.0, "b": 2.0, "k": 1.5})
        self.assertEqual(list(scoring.daily_losses(df, "b", "k").index), ["d2"])

    def test_weekly_blocks(self):
        days = pd.date_range("2026-01-05", periods=14)          # Monday 5 Jan to Sunday 18 Jan
        s = pd.Series([0.1] * 7 + [0.9] * 7, index=days)
        w = scoring.weekly_blocks(s)
        self.assertEqual(list(w.index.strftime("%Y-%m-%d")), ["2026-01-05", "2026-01-12"])
        np.testing.assert_allclose(w.values, [0.1, 0.15])       # second week clipped
        # a week with only three scored days is dropped
        short = pd.Series([0.1] * 3, index=pd.date_range("2026-01-19", periods=3))
        self.assertEqual(len(scoring.weekly_blocks(pd.concat([s, short]))), 2)
        # a week starting mid-week is assigned to its Monday
        mid = pd.Series([0.05] * 5, index=pd.date_range("2026-01-21", periods=5))   # Wed to Sun
        self.assertEqual(scoring.weekly_blocks(mid).index[0].strftime("%Y-%m-%d"), "2026-01-19")

    def test_zero_losses(self):
        self.assertEqual(float(scoring.normalised_differential([0.0], [0.0])[0]), 0.0)


class Correctors(unittest.TestCase):
    def _frame(self):
        days = pd.date_range("2026-01-01 16:00", periods=40, freq="D", tz="UTC")
        return pd.DataFrame({"station_id": "S1", "target_time": days,
                             "obs": np.arange(40, dtype=float), "mos": 0.0})

    def test_window_is_half_open_and_lagged(self):
        h = self._frame()
        t = h.iloc[[35]][["station_id", "target_time"]]            # valid on day index 35
        # window [t-32d, t-2d): day indices 3 .. 32 inclusive -> mean of 3..32 = 17.5
        np.testing.assert_allclose(correctors.rolling_bias(h, t), [17.5])

    def test_empty_window_and_unknown_station(self):
        h = self._frame()
        early = h.iloc[[1]][["station_id", "target_time"]]         # nothing 48 h earlier
        self.assertTrue(np.isnan(correctors.rolling_bias(h, early)[0]))
        other = pd.DataFrame({"station_id": ["S2"], "target_time": [h.target_time.iloc[35]]})
        self.assertTrue(np.isnan(correctors.rolling_bias(h, other)[0]))

    def test_forecast_uses_fallback(self):
        h = self._frame()
        t = h.iloc[[1, 35]][["station_id", "target_time"]].assign(mos=[10.0, 10.0])
        np.testing.assert_allclose(correctors.rbc_forecast(h, t, fallback=2.0), [12.0, 27.5])


class CaptureCams(unittest.TestCase):
    def _zip(self, d):
        import datetime as dt, zipfile
        path = Path(d) / "cams.zip"
        mos = "station_id;datetime;lead_time_hour;species;conc_mos_micrograms_per_m3\n" \
              "AT0001;2026-11-15 16:00:00;16;NO2;12.345678\nAT0001;2026-11-16 00:00:00;24;NO2;9.5\n" \
              "AT0002;2026-11-15 16:00:00;16;NO2;\n"
        raw = "station_id;datetime;lead_time_hour;species;conc_raw_micrograms_per_m3\n" \
              "AT0001;2026-11-17 00:00:00;48;NO2;7.0\n"
        with zipfile.ZipFile(path, "w") as z:
            z.writestr("mos_D0_NO2_hourly_2026-11-15_AT.csv", mos)
            z.writestr("raw_D2_NO2_hourly_2026-11-15_AT.csv", raw)
            z.writestr("station_list_2026-11-15.csv", "id;lat;lon\nAT0001;48;16\n")
        return path

    def test_request(self):
        import datetime as dt
        r = capture_cams.build_request(dt.date(2026, 11, 5), ["austria"])
        self.assertEqual((r["year"], r["month"], r["day"]), (["2026"], ["11"], ["05"]))
        self.assertEqual(r["country"], ["austria"])
        self.assertEqual(r["type"], ["raw", "mos_optimised"])

    def test_parse_and_manifest(self):
        import datetime as dt
        with tempfile.TemporaryDirectory() as d:
            z = self._zip(d)
            df = capture_cams.parse_zip(z)
            self.assertEqual(list(df.columns), capture_cams.COLUMNS)
            self.assertEqual(len(df), 4)
            self.assertEqual(set(df["slot"].dropna()), {"A", "C", "D"})
            self.assertEqual(df["value_ugm3"].isna().sum(), 1)
            self.assertEqual(df.loc[df.lead_time_hour == 16, "valid_time_utc"].iloc[0], "2026-11-15T16:00Z")
            out = Path(d) / "out"
            r1 = capture_cams.capture(dt.date(2026, 11, 15), out, archive=z)
            first = (out / "cams_2026-11-15.csv").read_bytes()
            r2 = capture_cams.capture(dt.date(2026, 11, 15), out, archive=z)
            self.assertEqual(first, (out / "cams_2026-11-15.csv").read_bytes())      # reproducible
            self.assertEqual(r1["manifest"], r2["manifest"])
            self.assertTrue(locking.verify_file(r1["manifest"], "cams_table", out / "cams_2026-11-15.csv"))
            self.assertEqual(r1["summary"]["stations"], 2)
            self.assertIn(b"12.3457", first)                                          # fixed precision


class Locking(unittest.TestCase):
    def test_manifest_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            a = Path(d) / "a.csv"; a.write_text("x,y\n1,2\n")
            man = locking.build_manifest("2026-11-14", {"cams_mos": a})
            self.assertTrue(locking.verify_file(man, "cams_mos", a))
            self.assertEqual(json.loads(locking.manifest_bytes(man)), man)
            a.write_text("x,y\n1,3\n")
            self.assertFalse(locking.verify_file(man, "cams_mos", a))
            self.assertFalse(locking.verify_file(man, "other", a))


if __name__ == "__main__":
    unittest.main()
