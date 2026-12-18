import contextlib
import datetime as dt
import io
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import fake_s3
from eaqf import lock_day, obs_freeze, score_run, store

UTC = dt.timezone.utc
ROOT = Path(__file__).resolve().parent.parent


class Steps(unittest.TestCase):
    def steps(self):
        text = (ROOT / ".github/workflows/lock-day.yml").read_text()
        parts = re.split(r"\n      - (?=name: |uses: |run: )", text)
        return {re.match(r"name: (.*)", p).group(1).strip(): p for p in parts[1:] if p.startswith("name: ")}

    def test_freeze_and_score_steps_do_not_depend_on_the_lock_result(self):
        steps = self.steps()
        order = [n for n in steps]
        self.assertEqual([n for n in order if n in ("Freeze observations", "Lock", "Timestamp the manifest",
                                                    "Score from frozen observations")],
                         ["Freeze observations", "Lock", "Timestamp the manifest", "Score from frozen observations"])
        self.assertNotIn("\n        if:", steps["Freeze observations"])        # first: runs whatever the lock does later
        for n in ("Lock", "Timestamp the manifest", "Score from frozen observations"):
            self.assertIn("if: ${{ !cancelled() }}", steps[n])                  # also after a failed earlier step
        self.assertIn("eaqf.obs_freeze", steps["Freeze observations"])
        self.assertIn("eaqf.score_run", steps["Score from frozen observations"])
        self.assertNotIn("steps.lock", "".join(steps.values()))                 # nothing keyed to the lock outcome

    def test_all_three_run_when_the_lock_says_already_locked(self):
        s3, out = fake_s3.FakeS3(), Path(tempfile.mkdtemp())
        s3.put_bytes("b", "dryrun/locked/2026/11/22/manifest_2026-11-22.json", b"{}")
        buf = io.StringIO()
        with mock.patch.object(store, "client", return_value=s3), mock.patch.dict("os.environ", {"R2_BUCKET": "b"}), \
                mock.patch.object(lock_day, "_now", return_value=dt.datetime(2026, 11, 22, 9, tzinfo=UTC)), \
                contextlib.redirect_stdout(buf):
            rc = lock_day.main(["--date", "2026-11-22", "--dry-run", "--out", str(out)])
        self.assertEqual((rc, json.loads(buf.getvalue())["status"]), (0, "already locked"))
        # the freeze and the scoring steps work on the same bucket state, independent of that result
        rep, rc = obs_freeze.run(s3, "b", dt.date(2026, 11, 22), out, True, dt.datetime(2026, 11, 22, 9, tzinfo=UTC))
        self.assertEqual(rc, 0)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(score_run.run(s3, "b", dt.datetime(2026, 11, 22, 9), out, True), 0)




if __name__ == "__main__":
    unittest.main()
