"""Daily losses and paired differentials (protocol draft v0, section 8)."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Protocol decision, 14 Nov 2026: a day is scored for a cell only if at least
# this many stations report; days below it are recorded and left out for all.
MIN_STATIONS_PER_DAY = 30


def daily_losses(df: pd.DataFrame, benchmark: str, contender: str,
                 obs: str = "obs", day: str = "day",
                 min_stations: int = MIN_STATIONS_PER_DAY) -> pd.DataFrame:
    """One row per day: station-mean losses of benchmark and contender.

    df holds one row per station and day for a single pollutant and slot.
    Days with fewer than min_stations stations are dropped (and should be
    recorded by the caller).
    """
    eb = df[benchmark] - df[obs]
    ek = df[contender] - df[obs]
    work = pd.DataFrame({
        day: df[day].values,
        "se_b": (eb ** 2).values, "se_k": (ek ** 2).values,
        "ae_b": eb.abs().values, "ae_k": ek.abs().values,
        "win": (ek.abs() < eb.abs()).astype(float).values
               + 0.5 * (ek.abs() == eb.abs()).astype(float).values,
    })
    g = work.groupby(day)
    out = g.mean()
    out["n_stations"] = g.size()
    out = out[out["n_stations"] >= min_stations].sort_index()
    return out.rename(columns={"se_b": "mse_b", "se_k": "mse_k",
                               "ae_b": "mae_b", "ae_k": "mae_k",
                               "win": "win_share"})


def normalised_differential(loss_b, loss_k):
    """(L_b - L_k) / (L_b + L_k), in [-1, 1]; 0 where both losses are 0."""
    loss_b = np.asarray(loss_b, dtype=float)
    loss_k = np.asarray(loss_k, dtype=float)
    tot = loss_b + loss_k
    return np.where(tot > 0, (loss_b - loss_k) / np.where(tot > 0, tot, 1.0), 0.0)


# Protocol decisions, 15 Nov 2026: the live comparison runs on calendar-week
# means (Monday to Sunday, UTC), a week counts if at least MIN_DAYS_PER_WEEK of
# its days were scored, and weekly means are clipped at +-WEEKLY_CLIP.
MIN_DAYS_PER_WEEK = 4
WEEKLY_CLIP = 0.15


def weekly_blocks(daily: pd.Series, min_days: int = MIN_DAYS_PER_WEEK,
                  clip: float = WEEKLY_CLIP) -> pd.Series:
    """Clipped calendar-week means of a daily series.

    daily   values indexed by date (anything pandas can turn into dates)
    Returns a series indexed by the Monday that starts each counted week, in
    order.  Weeks with fewer than min_days scored days are dropped.
    """
    s = pd.Series(np.asarray(daily, dtype=float), index=pd.to_datetime(daily.index)).dropna()
    monday = (s.index - pd.to_timedelta(s.index.dayofweek, unit="D")).normalize()
    g = s.groupby(monday)
    means = g.mean()[g.size() >= min_days].sort_index()
    return means.clip(-clip, clip)
