import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path

import fake_s3
from eaqf import release

UTC = dt.timezone.utc


class Release(unittest.TestCase):
    def setUp(self):
        self.s3 = fake_s3.FakeS3()
        self.work = Path(tempfile.mkdtemp())
        for day in ("2026-11-19", "2026-11-21"):
            p = f"dryrun/locked/{day.replace('-', '/')}/"
            man = {"files": {"t": {"file": f"cams_{day}.csv.gz", "sha256": "ab" * 32}}, "locked_utc": "x", "partial": False}
            self.s3.put_bytes("b", p + f"manifest_{day}.json", json.dumps(man).encode())
            for name in (f"cams_{day}.csv.gz", f"cams_{day}.zip", f"cams_slots_{day}.csv",
                         f"contender_30d_rbc_{day}.csv", f"observations_tail_{day}.csv.gz", f"manifest_{day}.json.ots"):
                self.s3.put_bytes("b", p + name, name.encode())

    def test_releases_forecasts_after_last_target_only_never_observations(self):
        now = dt.datetime(2026, 11, 23, 9, tzinfo=UTC)       # 19 Nov released (D+4 passed), 21 Nov not yet
        r = release.release(self.s3, "b", "pub", self.work, True, now)
        self.assertEqual(r["not_yet"], ["2026-11-21"])
        names = sorted(k.rsplit("/", 1)[-1] for k in r["released"])
        self.assertEqual(names, sorted(["cams_2026-11-19.csv.gz", "cams_2026-11-19.zip", "cams_slots_2026-11-19.csv",
                                        "contender_30d_rbc_2026-11-19.csv", "manifest_2026-11-19.json",
                                        "manifest_2026-11-19.json.ots"]))
        self.assertTrue(all(k.startswith("dryrun/forecasts/2026/11/19/") for k in r["released"]))
        self.assertFalse([k for k in self.s3.keys("pub") if "observations" in k])
        # unchanged bytes, so the manifest hashes still apply
        self.assertEqual(self.s3.objects[("pub", "dryrun/forecasts/2026/11/19/cams_2026-11-19.zip")], b"cams_2026-11-19.zip")
        index = json.loads(self.s3.objects[("pub", "dryrun/forecasts/index.json")])
        self.assertEqual(list(index["days"]), ["2026-11-19"])
        self.assertEqual(index["days"]["2026-11-19"]["sha256"], {"cams_2026-11-19.csv.gz": "ab" * 32})

    def test_boundary_and_write_once(self):
        self.assertFalse(release.releasable(dt.date(2026, 11, 19), dt.datetime(2026, 11, 22, 23, 59, tzinfo=UTC)))
        self.assertTrue(release.releasable(dt.date(2026, 11, 19), dt.datetime(2026, 11, 23, 0, 0, tzinfo=UTC)))
        now = dt.datetime(2026, 11, 26, 9, tzinfo=UTC)
        first = release.release(self.s3, "b", "pub", self.work, True, now)
        second = release.release(self.s3, "b", "pub", self.work, True, now)
        self.assertEqual(len(first["released"]), 12)
        self.assertEqual((second["released"], second["already"]), ([], 12))


if __name__ == "__main__":
    unittest.main()
