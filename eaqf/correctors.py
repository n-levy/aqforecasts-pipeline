"""The contender run by the service: 30d-RBC.

Definition, from the founding paper (Methods, "The diagnostic corrector"):
for a record at a station with valid time t, the correction is the unweighted
mean of (observation - CAMS-MOS) over that station's matched records, for the
same forecast slot, whose valid time lies in the half-open interval

    [t - 30 d - 48 h,  t - 48 h).

Every record in the interval counts once; no minimum count.  An empty window
falls back to a pooled constant (in the paper, the training-period mean
residual over all stations).  The forecast is CAMS-MOS plus the correction.

Note for live use: the interval is defined relative to the VALID time, not
the issue time.  For the 00 UTC issue on day D the most recent observation
used is 16 UTC on D-3 (slot A), 16 UTC on D-2 (slot B), 00 UTC on D-2
(slot C) and 00 UTC on D-1 (slot D).  The last of these is about 32 hours old
when the forecast is computed, so the live pipeline needs observations to be
retrievable within about 32 hours; whatever is missing at run time is simply
absent from the mean.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import timeutil

WINDOW_DAYS = 30
LATENCY_HOURS = 48


def rolling_bias(history: pd.DataFrame, targets: pd.DataFrame,
                 window_days: int = WINDOW_DAYS, latency_hours: int = LATENCY_HOURS) -> np.ndarray:
    return rolling_bias_counts(history, targets, window_days, latency_hours)[0]


def rolling_bias_counts(history: pd.DataFrame, targets: pd.DataFrame,
                        window_days: int = WINDOW_DAYS, latency_hours: int = LATENCY_HOURS):
    """Mean of (obs - mos) per station over [t - window - latency, t - latency).

    history  rows with station_id, target_time, obs, mos (one slot, one pollutant)
    targets  rows with station_id, target_time
    Returns (bias, n): arrays aligned with targets; bias is NaN where the
    window is empty, n is the number of matched records in the window.
    """
    h = history.dropna(subset=["obs", "mos"]).sort_values(["station_id", "target_time"])
    h = h.assign(_t=timeutil.utc_ns(h["target_time"]))
    out = np.full(len(targets), np.nan)
    counts = np.zeros(len(targets), dtype=int)
    window = np.timedelta64(window_days, "D")
    latency = np.timedelta64(latency_hours, "h")
    groups = {k: g for k, g in h.groupby("station_id", sort=False)}
    tgt = targets.reset_index(drop=True)
    tgt_ns = timeutil.utc_ns(tgt["target_time"])
    for station, idx in tgt.groupby("station_id", sort=False).indices.items():
        g = groups.get(station)
        if g is None:
            continue
        times = g["_t"].to_numpy()
        csum = np.concatenate([[0.0], np.cumsum((g["obs"] - g["mos"]).values.astype(float))])
        t = tgt_ns[idx]
        hi = np.searchsorted(times, t - latency, side="left")
        lo = np.searchsorted(times, t - latency - window, side="left")
        n = hi - lo
        counts[idx] = n
        with np.errstate(invalid="ignore", divide="ignore"):
            out[idx] = np.where(n > 0, (csum[hi] - csum[lo]) / np.where(n == 0, 1, n), np.nan)
    return out, counts


def rbc_forecast(history: pd.DataFrame, targets: pd.DataFrame, fallback: float,
                 window_days: int = WINDOW_DAYS, latency_hours: int = LATENCY_HOURS) -> np.ndarray:
    """CAMS-MOS plus the rolling bias; targets must carry a 'mos' column."""
    bias = rolling_bias(history, targets, window_days, latency_hours)
    return targets["mos"].to_numpy(dtype=float) + np.where(np.isnan(bias), fallback, bias)
