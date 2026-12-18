"""One representation of time keys for every join and window in the lock path and the shadow series.

utc_times: a column as datetime64[ns, UTC], from ISO strings, naive values (taken as UTC) or tz-aware values of any
unit.  utc_ns: the same instants as a naive numpy datetime64[ns] array (UTC), for window arithmetic; it never uses
Series.values, which drops the time zone (deprecated in pandas 3.1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TIME_DTYPE = "datetime64[ns, UTC]"


def utc_times(s) -> pd.Series:
    return pd.to_datetime(pd.Series(s), utc=True).dt.as_unit("ns")


def utc_ns(s) -> np.ndarray:
    return utc_times(s).dt.tz_convert(None).to_numpy(dtype="datetime64[ns]")
