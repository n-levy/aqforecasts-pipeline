"""End to end: lock_day.main --raw-step (protocol v1, contender PR30 = G) through the production writers and readers.

In-memory buckets (pipeline "b", archive "arch"); the only replacements are the two downloads: the CAMS station
product (capture_cams.capture -> a canonical table of the fixture stations) and the ADS grid request
(capture_raw.retrieve_grid -> a real netCDF zip of a synthetic 0.1 degree grid).  History slot tables are stored with
the lock writer, observation days with obs_freeze.freeze_one, the tail with obs_freeze.write_table, history RAW as
archive-format parquet files with manifests (and, for D-1, as the day's own locked raw40 file).
Observations satisfy obs - MOS = 1 + 0.3 RAW - 0.2 MOS exactly, so PR30 must equal
MOS + 1 + 0.3 RAW(D) - 0.2 MOS with RAW(D) from the locked raw40 file.
"""
import contextlib
import datetime as dt
import hashlib
import io
import json
import os
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import fake_s3
from eaqf import capture_cams, capture_eea, capture_raw, contender, lock_day, locking, obs_freeze, score_run, shadow_g, store
from test_capture_raw import grid_dataset

UTC = dt.timezone.utc
D = dt.date(2026, 11, 20)
ARCH_SCHEMA = pa.schema([("station_key", pa.large_string()), ("variable", pa.large_string()),
                         ("issue_time_utc", pa.timestamp("ms", tz="UTC")), ("lead_hour", pa.int64()),
                         ("raw40_mean", pa.float32())])


def fixture_stations(n=8):
    """Sampling points of the frozen station map whose CAMS station lies inside the synthetic grid, away from its edge."""
    arch = capture_raw.load_stations()
    arch = arch[arch.latitude.between(44.6, 49.4) & arch.longitude.between(5.6, 14.4)]
    ids = set(arch.station_key.str.removeprefix("EEA:"))
    m = capture_eea.load_station_map()
    m = m[m.cams_station_id.isin(ids) & ~m.duplicated(["cams_station_id", "pollutant"], keep=False)]
    return pd.concat([m[m.pollutant == p].head(n) for p in ("no2", "o3", "pm10", "pm25")], ignore_index=True)


def p_mos(i, vt):
    return 20.0 + i + (vt.dayofyear % 7) + 0.25 * (vt.hour == 16)


def p_raw(i, vt):                 # history RAW, exact in float32
    return 6.0 + 0.5 * i + ((vt.dayofyear + vt.hour) % 5)


def p_obs(i, vt):
    m = p_mos(i, vt)
    return m + 1 + 0.3 * p_raw(i, vt) - 0.2 * m


class LockPR30(unittest.TestCase):
    def setUp(self):
        self.s3, self.tmp = fake_s3.FakeS3(), Path(tempfile.mkdtemp())
        self.st = fixture_stations()
        self.idx = {k: i for i, k in enumerate(zip(self.st.cams_station_id, self.st.pollutant))}
        p = mock.patch.object(obs_freeze, "mapped_points", return_value=len(self.st))
        p.start()
        self.addCleanup(p.stop)
        for d in contender.history_days(D):
            self.lock_history(d)
            self.archive(d)
        self.obs = self.observations(D - dt.timedelta(days=obs_freeze.WINDOW_DAYS), D)
        log = {"errors": [], "urls": 1, "files": 1, "seconds": 1}
        for d in obs_freeze.daterange(D - dt.timedelta(days=obs_freeze.WINDOW_DAYS), D - dt.timedelta(days=3)):
            r = obs_freeze.freeze_one(self.s3, "b", d, obs_freeze.day_rows(self.obs, d), log, self.tmp / "freeze", True,
                                      dt.datetime.combine(d + dt.timedelta(days=3), dt.time(7), tzinfo=UTC), False, False)
            self.assertEqual(r["status"], "frozen")
        self.freeze_dir = self.tmp / "freeze_out"
        self.freeze_dir.mkdir()
        tail = obs_freeze.write_table(obs_freeze.tail_rows(self.obs, D), self.freeze_dir / obs_freeze.tail_name(D))
        (self.freeze_dir / (tail.name + ".json")).write_text(json.dumps({"rows": 1, "source": "freeze step download"}))
        # D-1's own locked RAW (the source the lock prefers over the archive)
        d1 = D - dt.timedelta(days=1)
        t = self.raw_rows(d1).rename(columns={"station_key": "cams_station_id", "variable": "pollutant",
                                              "issue_time_utc": "issue_time", "lead_hour": "lead", "raw40_mean": "raw_mean"})
        t["cams_station_id"] = t.cams_station_id.str.removeprefix("EEA:")
        t = t.assign(raw_max=t.raw_mean, raw_std=np.float32(0.0))
        path = capture_raw.write_raw40(t, self.tmp / f"raw40_{d1}.csv.gz")
        self.s3.put_bytes("b", store.day_prefix("locked", d1, True) + path.name, path.read_bytes())
        self.grid_zip = self.make_grid_zip(drop=None)

    # ---------------------------------------------------------------- fixtures
    def observations(self, first, last):
        times = pd.date_range(pd.Timestamp(first, tz="UTC"), pd.Timestamp(last, tz="UTC"), freq="8h")
        rows = [(r.station_id, r.country, r.pollutant, t, p_obs(i, t), 1, r.cams_station_id)
                for i, r in enumerate(self.st.itertuples()) for t in times if t.hour in (0, 16)]
        return obs_freeze.to_frozen_format(pd.DataFrame(rows, columns=obs_freeze.COLUMNS))

    def slot_rows(self, d, leads=None):
        rows = []
        for i, r in enumerate(self.st.itertuples()):
            for lead in (leads or capture_cams.SLOT_OF_LEAD):
                vt = pd.Timestamp(d, tz="UTC") + pd.Timedelta(hours=lead)
                for variant, v in (("mos", p_mos(i, vt)), ("raw", -999.0)):
                    rows.append((str(d), r.cams_station_id, r.country, r.pollutant.upper(), variant, lead,
                                 vt.strftime("%Y-%m-%dT%H:%MZ"), capture_cams.SLOT_OF_LEAD.get(lead), v))
        return pd.DataFrame(rows, columns=capture_cams.COLUMNS)

    def lock_history(self, d):
        out = self.tmp / "hist" / str(d)
        out.mkdir(parents=True)
        files = {"cams_slots": out / f"cams_slots_{d}.csv"}
        capture_cams.write_canonical(contender.slot_table(self.slot_rows(d)), files["cams_slots"])
        man = out / f"manifest_{d}.json"
        man.write_bytes(locking.manifest_bytes(locking.build_manifest(str(d), files)))
        store.put_day(self.s3, "b", "locked", d, list(files.values()) + [man], True)

    def raw_rows(self, d):
        rows = [("EEA:" + r.cams_station_id, r.pollutant, pd.Timestamp(d, tz="UTC"), lead,
                 p_raw(i, pd.Timestamp(d, tz="UTC") + pd.Timedelta(hours=lead)))
                for i, r in enumerate(self.st.itertuples()) for lead in capture_raw.LEADS]
        return pd.DataFrame(rows, columns=["station_key", "variable", "issue_time_utc", "lead_hour", "raw40_mean"])

    def archive(self, d):
        t = pa.Table.from_pandas(self.raw_rows(d), schema=ARCH_SCHEMA, preserve_index=False)
        path = self.tmp / f"arch_{d}.parquet"
        pq.write_table(t, path)
        data_key, man_key = shadow_g.archive_keys(d)
        self.s3.put_bytes("arch", data_key, path.read_bytes())
        self.s3.put_bytes("arch", man_key, json.dumps({"schema_version": 2, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}).encode())

    def make_grid_zip(self, drop):
        ds = grid_dataset()
        if drop:
            ds = ds.drop_vars(drop)
        nc, z = self.tmp / f"grid_{drop}.nc", self.tmp / f"grid_{drop}.zip"
        ds.to_netcdf(nc)
        with zipfile.ZipFile(z, "w") as zf:
            zf.write(nc, "ensemble.nc")
        return z

    # ---------------------------------------------------------------- running the lock
    def lock(self, at, grid=None, fail=False):
        grid = grid or self.grid_zip

        def fake_capture(day, out_dir, countries=None, archive=None, gzip_table=False):
            df = self.slot_rows(day, leads=range(0, 96))
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            (Path(out_dir) / f"cams_{day}.zip").write_bytes(b"PK test archive")
            capture_cams.write_canonical(df, Path(out_dir) / f"cams_{day}.csv.gz")
            return {"manifest": {}, "summary": capture_cams.summarise(df)}

        def fake_grid(day, zpath):
            if fail:
                raise RuntimeError("ADS: request failed")
            Path(zpath).write_bytes(Path(grid).read_bytes())

        buf = io.StringIO()
        out = self.tmp / f"lock_out_{at:%H%M}_{id(grid)}"
        real_write = shadow_g.write

        def keep(df, path):                 # the lock's PR30 table before rounding to the file
            self.locked_g = df.copy()
            real_write(df, path)
        with mock.patch.object(store, "client", return_value=self.s3), mock.patch.dict(os.environ, {"R2_BUCKET": "b"}), \
                mock.patch.object(capture_cams, "capture", side_effect=fake_capture), \
                mock.patch.object(capture_raw, "retrieve_grid", side_effect=fake_grid) as req, \
                mock.patch.object(shadow_g, "archive_client", return_value=(self.s3, "arch")), \
                mock.patch.object(shadow_g, "write", side_effect=keep), \
                mock.patch.object(lock_day, "_now", return_value=at), contextlib.redirect_stdout(buf):
            rc = lock_day.main(["--date", str(D), "--dry-run", "--raw-step", "--out", str(out), "--freeze-dir", str(self.freeze_dir)])
        return rc, json.loads(buf.getvalue()), req

    def stored(self, name):
        key = store.day_prefix("locked", D, True) + name
        if not store.exists(self.s3, "b", key):
            return None
        return store.get(self.s3, "b", key, self.tmp / "got" / name)

    def manifest(self):
        p = self.stored(f"manifest_{D}.json")
        return None if p is None else json.loads(p.read_text())

    def g(self):
        return pd.read_csv(self.stored(f"contender_g_{D}.csv"), dtype={"station_id": str, "cams_station_id": str})

    # ---------------------------------------------------------------- tests
    def test_complete_lock_designates_pr30_and_reproduces_g(self):
        rc, rep, _ = self.lock(dt.datetime(2026, 11, 20, 9, 7, tzinfo=UTC))
        self.assertEqual((rc, rep["status"], rep["partial"]), (0, "locked", False))
        m = self.manifest()
        self.assertEqual((m["contender"]["name"], m["contender"]["file_role"], m["raw_step"]["status"]), ("PR30", "contender_g", "complete"))
        self.assertEqual(set(m["files"]), {"cams_archive", "cams_table", "cams_slots", "contender_tail_observations",
                                           "contender_30d_rbc", "raw40", "contender_g"})
        self.assertEqual(m["raw_step"]["grid_file_sha256"], hashlib.sha256(self.grid_zip.read_bytes()).hexdigest())
        self.assertEqual(m["raw_step"]["missing_cells"], [])
        src = {e["day"]: e["source"] for e in m["raw_history"]["files"]}
        self.assertEqual((src[str(D - dt.timedelta(days=1))], m["raw_history"]["days_without_raw"]), ("locked", []))
        self.assertEqual(set(src.values()), {"locked", "archive"})
        for role in ("raw40", "contender_g"):
            self.assertEqual(locking.sha256_file(self.stored(m["files"][role]["file"])), m["files"][role]["sha256"])
        g, raw = self.g(), capture_raw.read_raw40(self.stored(f"raw40_{D}.csv.gz"))
        self.assertEqual(len(g), len(self.st) * 4)
        self.assertTrue(g.raw_available.all() and g.g_ugm3.notna().all() and not g.fallback.any())
        self.assertEqual(m["contender_g"]["cells_without_forecast"], [])
        # exact linear relation, with RAW of D from the locked file
        lead = {s: h for h, s in capture_cams.SLOT_OF_LEAD.items()}
        r = raw.set_index(["cams_station_id", "pollutant", "lead"]).raw_mean
        exp = []
        for row in g.itertuples():
            mo = p_mos(self.idx[(row.cams_station_id, row.pollutant)], pd.Timestamp(row.target_time_utc))
            exp.append(mo + 1 + 0.3 * float(r[(row.cams_station_id, row.pollutant, lead[row.slot])]) - 0.2 * mo)
        self.assertLess(np.abs(g.g_ugm3.to_numpy() - np.array(exp)).max(), 1e-4)     # file precision %.6f
        # the same as shadow_g on the same inputs, read back from the stored lock and the stored history
        slots = pd.read_csv(self.stored(f"cams_slots_{D}.csv"), dtype={"station_id": str})
        past, _, _ = lock_day.load_past_slots(self.s3, "b", D, self.tmp / "chk", True)
        frozen, _, _, _ = obs_freeze.load_window(self.s3, "b", D, self.tmp / "chk", True)
        obs = pd.concat([frozen, obs_freeze.read_table(self.stored(obs_freeze.tail_name(D)))], ignore_index=True)
        hist_raw, _, _ = lock_day.raw_history(self.s3, "b", D, self.tmp / "chk_raw", True)
        hist = shadow_g.history_rows(past, obs, capture_eea.load_station_map(), hist_raw)
        ref = shadow_g.forecast(D, slots, hist, shadow_g.raw_table(raw), capture_eea.load_station_map())
        path = self.tmp / "ref.csv"
        shadow_g.write(ref, path)
        self.assertEqual(path.read_bytes(), self.stored(f"contender_g_{D}.csv").read_bytes())
        self.assertLess(np.abs(ref.g_ugm3.to_numpy() - self.locked_g.g_ugm3.to_numpy()).max(), 1e-9)
        self.assertLess(np.abs(ref.g_ugm3.to_numpy() - np.array(exp)).max(), 1e-6)      # ridge 1e-6 on an exact fit
        # the shadow step writes nothing for a day locked with G
        with tempfile.TemporaryDirectory() as w:
            self.assertEqual(shadow_g.run_day(self.s3, "b", (self.s3, "arch"), D, Path(w), True,
                                              dt.datetime(2026, 11, 22, 16, tzinfo=UTC))["status"], "G locked with the day")
        self.assertFalse([k for k in self.s3.keys("b") if "/shadow/" in k])

    def test_scoring_uses_the_designated_contender(self):
        self.lock(dt.datetime(2026, 11, 20, 9, 7, tzinfo=UTC))
        key = store.day_prefix("locked", D, True) + f"manifest_{D}.json"
        self.s3.times[("b", key)] = dt.datetime(2026, 11, 20, 9, 10, tzinfo=UTC)     # the bucket's write time: on time
        log = {"errors": [], "urls": 1, "files": 1, "seconds": 1}
        obs = self.observations(D, D + dt.timedelta(days=1))
        r = obs_freeze.freeze_one(self.s3, "b", D, obs_freeze.day_rows(obs, D), log, self.tmp / "freeze", True,
                                  dt.datetime(2026, 11, 23, 7, tzinfo=UTC), False, False)
        self.assertEqual(r["status"], "frozen")
        out = self.tmp / "score_out"
        with contextlib.redirect_stdout(io.StringIO()):
            score_run.run(self.s3, "b", dt.datetime(2026, 11, 23, 8, tzinfo=UTC), out, True)
        paired = pd.read_csv(out / "paired_2026-11-20T16.csv", dtype={"station_id": str})
        a = paired[paired.slot == "A"].merge(self.g()[["station_id", "pollutant", "slot", "g_ugm3"]], on=["station_id", "pollutant", "slot"])
        self.assertEqual(len(a), len(self.st))
        self.assertLess(np.abs(a.contender - a.g_ugm3).max(), 1e-4)          # paired table is written with %.4f

    def test_raw_failure_before_1307_is_not_locked(self):
        rc, rep, _ = self.lock(dt.datetime(2026, 11, 20, 9, 7, tzinfo=UTC), fail=True)
        self.assertEqual((rc, rep["status"], rep["raw_step"]["status"]), (0, "incomplete", "failed"))
        self.assertIsNone(self.manifest())

    def test_raw_failure_from_1307_locks_partial_without_pr30(self):
        rc, rep, _ = self.lock(dt.datetime(2026, 11, 20, 13, 10, tzinfo=UTC), fail=True)
        m = self.manifest()
        self.assertEqual((rc, m["partial"], m["raw_step"]["status"]), (0, True, "failed"))
        self.assertNotIn("raw40", m["files"])
        g = self.g()
        self.assertTrue(g.g_ugm3.isna().all() and not g.raw_available.any() and g.cams_mos_ugm3.notna().all())
        self.assertEqual(len(m["contender_g"]["cells_without_forecast"]), 16)

    def test_too_late_for_a_request_locks_partial(self):
        rc, rep, req = self.lock(dt.datetime(2026, 11, 20, 13, 31, tzinfo=UTC))
        req.assert_not_called()
        m = self.manifest()
        self.assertEqual((m["partial"], m["raw_step"]["status"]), (True, "skipped"))
        self.assertTrue(self.g().g_ugm3.isna().all())

    def test_missing_pollutant_in_the_grid(self):
        z = self.make_grid_zip(drop="pm2p5_conc")
        rc, rep, _ = self.lock(dt.datetime(2026, 11, 20, 9, 7, tzinfo=UTC), grid=z)
        self.assertEqual((rep["status"], rep["raw_step"]["status"]), ("incomplete", "incomplete"))
        self.assertIsNone(self.manifest())
        rc, rep, _ = self.lock(dt.datetime(2026, 11, 20, 13, 10, tzinfo=UTC), grid=z)
        m = self.manifest()
        self.assertEqual((m["partial"], m["raw_step"]["status"]), (True, "incomplete"))
        self.assertEqual(m["raw_step"]["missing_cells"], [f"pm25/{h}" for h in capture_raw.LEADS])
        self.assertEqual(m["contender_g"]["cells_without_forecast"], [f"pm25/{s}" for s in "ABCD"])
        g = self.g()
        self.assertTrue(g[g.pollutant != "pm25"].g_ugm3.notna().all() and g[g.pollutant == "pm25"].g_ugm3.isna().all())


    def test_history_day_without_raw_is_reported_not_imputed(self):
        gap = D - dt.timedelta(days=10)
        self.s3.objects.pop(("arch", shadow_g.archive_keys(gap)[1]))       # no archive manifest: no RAW for that day
        rc, rep, _ = self.lock(dt.datetime(2026, 11, 20, 9, 7, tzinfo=UTC))
        m = self.manifest()
        self.assertEqual((m["partial"], m["raw_history"]["days_without_raw"]), (False, [str(gap)]))
        self.assertLess(m["contender_g"]["history_records_with_raw"], m["contender_g"]["history_records"])
        self.assertTrue(self.g().g_ugm3.notna().all())


if __name__ == "__main__":
    unittest.main()
