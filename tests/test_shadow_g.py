import datetime as dt
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import hashlib
import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import fake_s3
from eaqf import capture_cams, capture_eea, contender, locking, obs_freeze, shadow_g, store

D = dt.date(2026, 11, 15)
LEADS = {"A": 16, "C": 24, "B": 40, "D": 48}
STATIONS = [f"XX{i:04d}A" for i in range(12)]
MAP = pd.DataFrame({"station_id": [f"SPO-{s}" for s in STATIONS], "pollutant": "no2", "cams_station_id": STATIONS})


def mos_value(st, vt):
    return 10.0 + STATIONS.index(st) + (vt.dayofyear % 7)


def raw_value(st, issue, lead):
    vt = issue + pd.Timedelta(hours=lead)      # a function of the valid time, so one observation fits every slot
    return 5.0 + 0.5 * STATIONS.index(st) + ((vt.dayofyear + vt.hour) % 5)


def slots(day, stations=STATIONS):
    rows = []
    for st in stations:
        for slot, lead in LEADS.items():
            vt = pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=lead)
            for variant, val in (("mos", mos_value(st, vt)), ("raw", -999.0)):     # site raw must never be used
                rows.append(dict(run_date=str(day), station_id=st, country="XX", pollutant="NO2", variant=variant,
                                 slot=slot, valid_time_utc=vt.strftime("%Y-%m-%dT%H:%MZ"), value_ugm3=val))
    return pd.DataFrame(rows)


def raw_table(days, stations=STATIONS):
    rows = [dict(cams_station_id=st, pollutant="no2", issue_time=pd.Timestamp(d, tz="UTC"), lead=lead,
                 raw_mean=raw_value(st, pd.Timestamp(d, tz="UTC"), lead))
            for d in days for st in stations for lead in LEADS.values()]
    return shadow_g.raw_table(pd.DataFrame(rows))


def observations():
    """obs - MOS = 1 + 0.3 RAW - 0.2 MOS exactly, so G must reproduce obs."""
    rows = []
    for d in contender.history_days(D):
        for st in STATIONS:
            for slot, lead in LEADS.items():
                vt = pd.Timestamp(d, tz="UTC") + pd.Timedelta(hours=lead)
                m, r = mos_value(st, vt), raw_value(st, pd.Timestamp(d, tz="UTC"), lead)
                rows.append(dict(station_id=f"SPO-{st}", pollutant="no2", target_time=vt, obs=m + 1 + 0.3 * r - 0.2 * m))
    return pd.DataFrame(rows).drop_duplicates(["station_id", "target_time"])


def truth(st, vt, lead):
    m, r = mos_value(st, vt), raw_value(st, pd.Timestamp(D, tz="UTC"), lead)
    return m + 1 + 0.3 * r - 0.2 * m


class ShadowG(unittest.TestCase):
    def setUp(self):
        past = [slots(d) for d in contender.history_days(D)]
        self.hist = shadow_g.history_rows(past, observations(), MAP, raw_table(contender.history_days(D)))

    def test_exact_linear_relation_is_recovered(self):
        out = shadow_g.forecast(D, slots(D), self.hist, raw_table([D]), MAP)
        self.assertEqual(len(out), 12 * 4)
        self.assertTrue(out.raw_available.all())
        exp = [truth(c, pd.Timestamp(t), LEADS[s]) for c, t, s in zip(out.cams_station_id, out.target_time_utc, out.slot)]
        self.assertLess(np.abs(out.g_ugm3.to_numpy() - np.array(exp)).max(), 1e-6)
        self.assertFalse(out.fallback.any())          # 12 stations x 30 days = 360 >= 200 records per window
        self.assertTrue(np.allclose(out.beta_raw, 0.3) and np.allclose(out.gamma_mos, -0.2) and np.allclose(out.alpha, 1.0))

    def test_small_windows_use_the_fallback(self):
        hist = self.hist[self.hist.cams_station_id.isin(STATIONS[:3])]    # 3 x 30 = 90 < 200 records
        out = shadow_g.forecast(D, slots(D), hist, raw_table([D]), MAP)
        self.assertTrue(out.fallback.all())
        self.assertTrue(out.g_ugm3.notna().all())

    def test_missing_raw_is_recorded_not_imputed(self):
        out = shadow_g.forecast(D, slots(D), self.hist, raw_table([D], STATIONS[1:]), MAP)
        miss = out[out.cams_station_id == STATIONS[0]]
        self.assertFalse(miss.raw_available.any())
        self.assertTrue(miss.g_ugm3.isna().all() and miss.cams_mos_ugm3.notna().all())
        self.assertTrue(out[out.cams_station_id != STATIONS[0]].g_ugm3.notna().all())
        none = shadow_g.forecast(D, slots(D), self.hist, None, MAP)
        self.assertTrue(none.g_ugm3.isna().all() and not none.raw_available.any())

    def test_history_without_raw_is_left_out(self):
        h = self.hist.copy()
        h.loc[h.index[:50], "raw_mean"] = np.nan
        out = shadow_g.forecast(D, slots(D), h, raw_table([D]), MAP)
        self.assertTrue(out.g_ugm3.notna().all())
        self.assertLess(out.window_records.max(), 360)

    def test_duplicate_mos_fails(self):
        s = slots(D)
        with self.assertRaises(AssertionError):
            shadow_g.forecast(D, pd.concat([s, s[s.variant == "mos"].head(1)]), self.hist, raw_table([D]), MAP)

    def test_raw_missing_day_waits_then_is_recorded(self):
        lock = {"manifest_key": "dryrun/locked/x", "manifest_sha256": "0" * 64, "slots": slots(D),
                "tail": pd.DataFrame(columns=["station_id", "pollutant", "target_time", "obs"]), "tail_stored": False}
        past = [slots(d) for d in contender.history_days(D)]
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(shadow_g.store, "exists", return_value=False), \
                mock.patch.object(shadow_g.store, "put_day", return_value=[]) as put, \
                mock.patch.object(shadow_g, "locked_files", return_value=lock), \
                mock.patch.object(shadow_g, "raw_day", return_value=(None, "not in archive")), \
                mock.patch("eaqf.lock_day.load_past_slots", return_value=(past, {}, [])), \
                mock.patch.object(shadow_g.obs_freeze, "load_window", return_value=(observations(), [], [], [])), \
                mock.patch.object(shadow_g.capture_eea, "load_station_map", return_value=MAP):
            early = dt.datetime(2026, 11, 16, 12, tzinfo=dt.timezone.utc)
            self.assertEqual(shadow_g.run_day(None, "b", None, D, Path(tmp), True, early)["status"], "pending")
            put.assert_not_called()
            late = dt.datetime(2026, 11, 18, 1, tzinfo=dt.timezone.utc)
            r = shadow_g.run_day(None, "b", None, D, Path(tmp), True, late)
            self.assertEqual((r["status"], r["issued"], r["with_raw"]), ("raw_missing", 0, 0))
            put.assert_called_once()
            self.assertEqual(put.call_args.args[2], "shadow")


# ---------------------------------------------------------------------------------------------------------------
# Regression for dry run 47698196288 (1-5 Dec 2026): every input written by the production writers and read back by
# the production readers (lock: capture_cams.write_canonical + store.put_day "locked"; frozen days: obs_freeze.freeze_one;
# tail: obs_freeze.write_table; archive: a parquet with the archive's own column types, issue_time_utc
# timestamp[ms, tz=UTC], and its manifest), then shadow_g.run_day end to end against an in-memory bucket.
ARCH_SCHEMA = pa.schema([("station_key", pa.large_string()), ("variable", pa.large_string()),
                         ("issue_time_utc", pa.timestamp("ms", tz="UTC")), ("lead_hour", pa.int64()),
                         ("raw40_mean", pa.float32())])
P_D = dt.date(2026, 11, 15)
UTC = dt.timezone.utc


def p_stations(n=8):
    m = capture_eea.load_station_map()
    m = m[~m.duplicated(["cams_station_id", "pollutant"], keep=False)]
    return pd.concat([m[m.pollutant == p].head(n) for p in ("no2", "o3", "pm10", "pm25")], ignore_index=True)


def p_mos(i, vt):          # 4 decimals at most: the lock writes CAMS values with %.4f
    return 10.0 + i + (vt.dayofyear % 7) + 0.25 * (vt.hour == 16)


def p_raw(i, vt):          # exact in float32, as the archive stores raw40_mean
    return 5.0 + 0.5 * i + ((vt.dayofyear + vt.hour) % 5)


def p_obs(i, vt):
    m = p_mos(i, vt)
    return m + 1 + 0.3 * p_raw(i, vt) - 0.2 * m


class ProductionPaths(unittest.TestCase):
    def setUp(self):
        self.s3, self.tmp = fake_s3.FakeS3(), Path(tempfile.mkdtemp())
        self.st = p_stations()
        p = mock.patch.object(obs_freeze, "mapped_points", return_value=len(self.st))
        p.start()
        self.addCleanup(p.stop)
        last = P_D + dt.timedelta(days=1)
        for d in obs_freeze.daterange(P_D - dt.timedelta(days=contender.HISTORY_DAYS), last):
            self.lock(d)
            self.archive(d)
        frozen = self.observations(P_D - dt.timedelta(days=obs_freeze.WINDOW_DAYS), last)
        log = {"errors": [], "urls": 1, "files": 1, "seconds": 1}
        for d in obs_freeze.daterange(P_D - dt.timedelta(days=obs_freeze.WINDOW_DAYS), last - dt.timedelta(days=3)):
            r = obs_freeze.freeze_one(self.s3, "b", d, obs_freeze.day_rows(frozen, d), log, self.tmp / "freeze", True,
                                      dt.datetime.combine(d + dt.timedelta(days=3), dt.time(8), tzinfo=UTC), False, False)
            self.assertEqual(r["status"], "frozen")
        self.frozen = frozen

    def observations(self, first, last):
        times = pd.date_range(pd.Timestamp(first, tz="UTC"), pd.Timestamp(last, tz="UTC"), freq="8h")
        rows = [(r.station_id, r.country, r.pollutant, t, p_obs(i, t), 1, r.cams_station_id)
                for i, r in enumerate(self.st.itertuples()) for t in times if t.hour in (0, 16)]
        return obs_freeze.to_frozen_format(pd.DataFrame(rows, columns=obs_freeze.COLUMNS))

    def lock(self, d):
        """The files lock_day.main stores for day d: the canonical slot table, the tail (from D-14 on) and the manifest."""
        out = self.tmp / "lock" / str(d); out.mkdir(parents=True)
        rows = []
        for i, r in enumerate(self.st.itertuples()):
            for lead, slot in capture_cams.SLOT_OF_LEAD.items():
                vt = pd.Timestamp(d, tz="UTC") + pd.Timedelta(hours=lead)
                for variant, v in (("mos", p_mos(i, vt)), ("raw", -999.0)):
                    rows.append((str(d), r.cams_station_id, r.country, r.pollutant.upper(), variant, slot,
                                 vt.strftime("%Y-%m-%dT%H:%MZ"), v))
        files = {"cams_slots": out / f"cams_slots_{d}.csv"}
        capture_cams.write_canonical(contender.slot_table(pd.DataFrame(rows, columns=contender.SLOT_COLUMNS)), files["cams_slots"])
        if d >= P_D:
            obs = self.observations(d - dt.timedelta(days=3), d)
            files["contender_tail_observations"] = obs_freeze.write_table(obs_freeze.tail_rows(obs, d), out / obs_freeze.tail_name(d))
        man = out / f"manifest_{d}.json"
        man.write_bytes(locking.manifest_bytes(locking.build_manifest(str(d), files)))
        store.put_day(self.s3, "b", "locked", d, list(files.values()) + [man], True)

    def archive(self, d):
        """One archive day as the archive bucket holds it (extra variable and lead included), with its manifest."""
        rows = [("EEA:" + r.cams_station_id, var, pd.Timestamp(d, tz="UTC"), lead,
                 p_raw(i, pd.Timestamp(d, tz="UTC") + pd.Timedelta(hours=lead)))
                for i, r in enumerate(self.st.itertuples()) for var in (r.pollutant, "co") for lead in (1, 16, 24, 40, 48)]
        t = pa.table(list(zip(*rows)), schema=ARCH_SCHEMA)
        path = self.tmp / f"arch_{d}.parquet"
        pq.write_table(t, path)
        data_key, man_key = shadow_g.archive_keys(d)
        self.s3.put_bytes("arch", data_key, path.read_bytes())
        self.s3.put_bytes("arch", man_key, json.dumps({"schema_version": 2, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}).encode())

    def run_day(self, d):
        return shadow_g.run_day(self.s3, "b", (self.s3, "arch"), d, self.tmp / "work" / str(d), True,
                                dt.datetime.combine(d + dt.timedelta(days=1), dt.time(12), tzinfo=UTC))

    def stored(self, d):
        key = store.day_prefix("shadow", d, True) + f"shadow_g_{d}.csv"
        return pd.read_csv(store.get(self.s3, "b", key, self.tmp / f"s_{d}.csv"), dtype={"station_id": str})

    def check(self, d):
        out = self.stored(d)
        self.assertEqual(len(out), len(self.st) * 4)
        self.assertTrue(out.raw_available.all() and out.g_ugm3.notna().all() and not out.fallback.any())
        idx = {k: i for i, k in enumerate(zip(self.st.cams_station_id, self.st.pollutant))}
        exp = [p_obs(idx[(c, p)], pd.Timestamp(t)) for c, p, t in zip(out.cams_station_id, out.pollutant, out.target_time_utc)]
        self.assertLess(np.abs(out.g_ugm3.to_numpy() - np.array(exp)).max(), 1e-6)

    def test_run_day_from_archive_then_from_stored_extracts(self):
        r = self.run_day(P_D)            # RAW of every day made from the archive files, extracts stored
        self.assertEqual(r["status"], "computed", r)
        self.check(P_D)
        man = json.loads(store.get(self.s3, "b", store.day_prefix("shadow", P_D, True) + f"manifest_shadow_g_{P_D}.json",
                                   self.tmp / "m.json").read_text())
        self.assertEqual((man["raw"]["issue_day"], man["raw"]["history_days_without_raw"]), ("archive", []))
        self.assertTrue(man["lock"]["tail_stored"])
        self.assertEqual(man["history"]["records"], man["history"]["records_with_raw"])
        # an extract as commit 4b60111 stored it (issue_time naive timestamp[ms]) must read the same
        legacy = P_D - dt.timedelta(days=2)
        ext = pd.read_parquet(store.get(self.s3, "b", shadow_g.extract_key(legacy), self.tmp / "e.parquet"))
        self.assertEqual(str(ext.issue_time.dtype), shadow_g.TIME_DTYPE)
        old = pa.table({"cams_station_id": ext.cams_station_id, "pollutant": ext.pollutant,
                        "issue_time": pa.array(ext.issue_time.dt.tz_localize(None).dt.as_unit("ms"), pa.timestamp("ms")),
                        "lead": ext.lead, "raw_mean": ext.raw_mean})
        pq.write_table(old, self.tmp / "old.parquet")
        self.s3.put_bytes("b", shadow_g.extract_key(legacy), (self.tmp / "old.parquet").read_bytes())
        nxt = P_D + dt.timedelta(days=1)
        r = self.run_day(nxt)            # history RAW from the stored extracts (one legacy), issue day from the archive
        self.assertEqual(r["status"], "computed", r)
        self.check(nxt)

    def test_failed_day_writes_nothing_and_is_retried(self):
        with mock.patch.object(shadow_g, "forecast", side_effect=TypeError("boom")), self.assertRaises(TypeError):
            self.run_day(P_D)            # main() records this day as "failed"
        self.assertFalse([k for k in self.s3.keys("b") if "/shadow/" in k])
        self.assertEqual(self.run_day(P_D)["status"], "computed")


if __name__ == "__main__":
    unittest.main()
