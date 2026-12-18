import datetime as dt
import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import fake_s3
from eaqf import locking, store, verify_lock

ROOT = Path(__file__).resolve().parent.parent


class Gzip(unittest.TestCase):
    CODE = ("import pandas as pd; from eaqf import locking; "
            "df = pd.DataFrame({'a': [1.5, 2.25, None], 'b': ['x', 'y', 'z']}); "
            "import hashlib; print(hashlib.sha256(locking.csv_gz_bytes(df, float_format='%.4f', na_rep='')).hexdigest())")

    def test_same_hash_in_two_separate_runs(self):
        hashes = []
        for _ in range(2):
            out = subprocess.run([sys.executable, "-c", self.CODE], cwd=ROOT, capture_output=True, text=True, check=True)
            hashes.append(out.stdout.strip())
        df = pd.DataFrame({"a": [1.5, 2.25, None], "b": ["x", "y", "z"]})
        local = hashlib.sha256(locking.csv_gz_bytes(df, float_format="%.4f", na_rep="")).hexdigest()
        self.assertEqual(hashes[0], hashes[1])
        self.assertEqual(hashes[0], local)

    def test_header_has_no_time_and_no_name(self):
        data = locking.csv_gz_bytes(pd.DataFrame({"a": [1]}))
        self.assertEqual(data[4:8], b"\x00\x00\x00\x00")          # mtime 0
        self.assertEqual(data[3] & 0x08, 0)                       # no FNAME flag
        import gzip
        self.assertEqual(gzip.decompress(data).decode(), "a\n1\n")


class Reading(unittest.TestCase):
    def test_get_csv_reads_gz_and_plain(self):
        s3, work = fake_s3.FakeS3(), Path(tempfile.mkdtemp())
        df = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
        s3.put_bytes("b", "p/new.csv.gz", locking.csv_gz_bytes(df))
        s3.put_bytes("b", "p/old.csv", df.to_csv(index=False).encode())
        for name in ("new.csv", "old.csv"):
            key, got = store.get_csv(s3, "b", "p/", name, work)
            self.assertTrue(key.startswith("p/" + name))
            pd.testing.assert_frame_equal(got, df)
        self.assertEqual(store.get_csv(s3, "b", "p/", "none.csv", work), (None, None))

    def test_verify_lock_hashes_the_gz_as_stored(self):
        folder = Path(tempfile.mkdtemp())
        gz = folder / "cams_2026-11-22.csv.gz"
        gz.write_bytes(locking.csv_gz_bytes(pd.DataFrame({"a": [1]})))
        manifest = locking.build_manifest("2026-11-22", {"cams_table": gz})
        (folder / "manifest_2026-11-22.json").write_bytes(locking.manifest_bytes(manifest))
        self.assertEqual(verify_lock.verify(folder), ([("cams_2026-11-22.csv.gz", "ok")], True))
        gz.write_bytes(gz.read_bytes() + b"x")
        self.assertEqual(verify_lock.verify(folder)[1], False)




if __name__ == "__main__":
    unittest.main()
