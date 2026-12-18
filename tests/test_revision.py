import unittest

import pandas as pd

from eaqf import revision_check


def table(values):
    return pd.DataFrame({"station_id": [f"S{i}" for i in range(len(values))], "pollutant": "NO2", "variant": "mos",
                         "slot": "A", "value_ugm3": values})


class Revision(unittest.TestCase):
    def test_compare(self):
        old = table([1.0, None, 3.0, 4.0])
        new = table([1.0, 2.0, None, 4.5])
        c = revision_check.compare(old, new)["NO2_A"]
        self.assertEqual((c["with_value_stored"], c["with_value_now"]), (3, 3))
        self.assertEqual((c["appeared"], c["disappeared"], c["changed"]), (1, 1, 1))
        self.assertAlmostEqual(c["max_abs_change"], 0.5)
        self.assertEqual(revision_check.total({"x": c})["appeared"], 1)


if __name__ == "__main__":
    unittest.main()
