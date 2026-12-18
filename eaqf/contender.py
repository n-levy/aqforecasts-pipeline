"""Daily production of the contender forecast (30d-RBC) for one issue day.

Inputs
  today's CAMS table           (capture_cams, issue day D)
  CAMS slot tables of D-32..D-1 (the benchmark forecasts whose valid times
                                fall in the 30-day windows)
  observations                 (capture_eea; hours 00 and 16 UTC suffice)
  the frozen station table

Output: one row per sampling point, pollutant and slot, with the benchmark
value and the contender value.  A sampling point without any matched record
in its window gets no contender forecast (the row is kept, with the count 0
and empty values) and is not scored for that slot and day.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from . import correctors, timeutil

HISTORY_DAYS = 32          # issue days D-32 .. D-1 cover every window
SLOT_COLUMNS = ["run_date", "station_id", "country", "pollutant", "variant", "slot",
                "valid_time_utc", "value_ugm3"]
COLUMNS = ["issue_date", "station_id", "cams_station_id", "pollutant", "slot", "target_time_utc",
           "cams_mos_ugm3", "correction_ugm3", "n_window", "contender_ugm3"]


def history_days(day: dt.date) -> list[dt.date]:
    return [day - dt.timedelta(days=k) for k in range(HISTORY_DAYS, 0, -1)]


def slot_table(cams: pd.DataFrame) -> pd.DataFrame:
    """Rows of the scored slots only (both variants), a small file kept per day."""
    out = cams[cams["slot"].notna()][SLOT_COLUMNS]
    return out.sort_values(["pollutant", "variant", "station_id", "slot"], kind="mergesort").reset_index(drop=True)


def _mos(slots: pd.DataFrame) -> pd.DataFrame:
    m = slots[(slots["variant"] == "mos") & slots["value_ugm3"].notna()].reset_index(drop=True)
    return pd.DataFrame({
        "cams_station_id": m["station_id"].astype(str),
        "pollutant": m["pollutant"].str.lower(),
        "slot": m["slot"],
        "target_time": timeutil.utc_times(m["valid_time_utc"]),
        "mos": m["value_ugm3"].astype(float),
    })


def _link(station_map: pd.DataFrame) -> pd.DataFrame:
    return station_map[["station_id", "pollutant", "cams_station_id"]].drop_duplicates(["station_id", "pollutant"])


def build_history(past_slots, obs: pd.DataFrame, station_map: pd.DataFrame) -> pd.DataFrame:
    """Matched (obs, mos) records by sampling point, pollutant, slot and valid time."""
    cols = ["station_id", "pollutant", "slot", "target_time", "obs", "mos"]
    past = [p for p in past_slots if p is not None and len(p)]
    if not past or obs.empty:
        return pd.DataFrame(columns=cols)
    mos = pd.concat([_mos(p) for p in past], ignore_index=True)
    o = obs[["station_id", "pollutant", "target_time", "obs"]].copy()
    o["target_time"] = timeutil.utc_times(o["target_time"])
    h = o.merge(_link(station_map), on=["station_id", "pollutant"]).merge(
        mos, on=["cams_station_id", "pollutant", "target_time"])
    return h[cols]


def forecast(issue_date: dt.date, today_slots: pd.DataFrame, history: pd.DataFrame,
             station_map: pd.DataFrame) -> pd.DataFrame:
    tgt = _mos(today_slots)
    tgt = tgt.merge(_link(station_map), on=["cams_station_id", "pollutant"])
    parts = []
    for (pollutant, slot), t in tgt.groupby(["pollutant", "slot"], sort=True):
        h = history[(history["pollutant"] == pollutant) & (history["slot"] == slot)]
        t = t.reset_index(drop=True)
        if len(h):
            bias, n = correctors.rolling_bias_counts(h, t)
        else:
            bias, n = np.full(len(t), np.nan), np.zeros(len(t), dtype=int)
        corr = bias                      # NaN where the window is empty: no forecast issued
        parts.append(pd.DataFrame({
            "issue_date": str(issue_date),
            "station_id": t["station_id"], "cams_station_id": t["cams_station_id"],
            "pollutant": pollutant, "slot": slot,
            "target_time_utc": t["target_time"].dt.strftime("%Y-%m-%dT%H:%MZ"),
            "cams_mos_ugm3": t["mos"], "correction_ugm3": corr, "n_window": n,
            "contender_ugm3": t["mos"] + corr,
        }))
    if not parts:
        return pd.DataFrame(columns=COLUMNS)
    out = pd.concat(parts, ignore_index=True)[COLUMNS]
    return out.sort_values(["pollutant", "slot", "station_id"], kind="mergesort").reset_index(drop=True)


def write(df: pd.DataFrame, path) -> None:
    df.to_csv(path, index=False, float_format="%.4f", lineterminator="\n", na_rep="")
