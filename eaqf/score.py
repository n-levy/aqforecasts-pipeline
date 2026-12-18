"""Scoring of one target time (protocol draft v1, sections 7 and 8).

A target time is 00 or 16 UTC on some day.  Two slots end at each target:
at 16 UTC slot A (issued that day) and slot B (issued the day before); at
00 UTC slot C (issued the day before) and slot D (issued two days before).

Scoring happens at the first scheduled run at least 48 hours after the target
time, on the observations retrievable then.  The observation snapshot is
stored with its retrieval time and is never replaced; neither are the scores.

For each pollutant and slot (a cell) the comparison uses the sampling points
that have an observation, a benchmark value and a contender value.  A cell is
scored for the day only if at least 30 such sampling points exist.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from .scoring import MIN_STATIONS_PER_DAY, normalised_differential

WAIT_HOURS = 48
TARGET_HOURS = (0, 16)
SLOTS_AT_HOUR = {16: (("A", 16), ("B", 40)), 0: (("C", 24), ("D", 48))}
POLLUTANTS = ("no2", "o3", "pm10", "pm25")
PAIRED_COLUMNS = ["target_time_utc", "issue_date", "pollutant", "slot", "station_id", "cams_station_id",
                  "obs", "cams_mos", "contender", "cams_raw"]
SCORE_COLUMNS = ["target_time_utc", "target_date", "issue_date", "pollutant", "slot", "status", "n",
                 "n_benchmark_and_obs", "mse_b", "mse_k", "mae_b", "mae_k", "win_share",
                 "r_mse", "r_mae", "n_raw", "mse_raw", "mae_raw"]


def issue_dates(target: dt.datetime) -> dict:
    """Slot -> issue date for the slots that end at this target time."""
    if target.hour not in SLOTS_AT_HOUR or target.minute or target.second:
        raise ValueError("target must be 00 or 16 UTC")
    return {slot: (target - dt.timedelta(hours=lead)).date() for slot, lead in SLOTS_AT_HOUR[target.hour]}


def due_targets(now: dt.datetime, lookback_days: int = 6) -> list[dt.datetime]:
    """Target times at least WAIT_HOURS old, oldest first, within the lookback."""
    now = now.replace(tzinfo=None) if now.tzinfo else now
    latest = now - dt.timedelta(hours=WAIT_HOURS)
    day = (latest - dt.timedelta(days=lookback_days)).date()
    out = []
    while day <= latest.date():
        for h in TARGET_HOURS:
            t = dt.datetime.combine(day, dt.time(h))
            if latest - dt.timedelta(days=lookback_days) <= t <= latest:
                out.append(t)
        day += dt.timedelta(days=1)
    return out


def paired_table(target: dt.datetime, obs: pd.DataFrame, contender_by_issue: dict, slots_by_issue: dict) -> pd.DataFrame:
    """One row per sampling point, pollutant and slot with every value available.

    obs                 station_id, pollutant, target_time, obs (any hours; filtered here)
    contender_by_issue  issue date -> locked contender table (or None)
    slots_by_issue      issue date -> locked CAMS slot table (or None), for the raw reference
    """
    stamp = target.strftime("%Y-%m-%dT%H:%MZ")
    o = obs[pd.to_datetime(obs["target_time"], utc=True) == pd.Timestamp(target, tz="UTC")]
    o = o[["station_id", "pollutant", "obs"]].drop_duplicates(["station_id", "pollutant"])
    parts = []
    for slot, issue in issue_dates(target).items():
        fc = contender_by_issue.get(issue)
        if fc is None:
            continue
        f = fc[(fc["slot"] == slot) & (fc["target_time_utc"] == stamp)]
        f = f[["station_id", "cams_station_id", "pollutant", "cams_mos_ugm3", "contender_ugm3"]].rename(
            columns={"cams_mos_ugm3": "cams_mos", "contender_ugm3": "contender"})
        sl = slots_by_issue.get(issue)
        if sl is not None:
            r = sl[(sl["variant"] == "raw") & (sl["slot"] == slot) & (sl["valid_time_utc"] == stamp)]
            r = pd.DataFrame({"cams_station_id": r["station_id"].astype(str).values,
                              "pollutant": r["pollutant"].str.lower().values,
                              "cams_raw": r["value_ugm3"].astype(float).values})
            f = f.merge(r.drop_duplicates(["cams_station_id", "pollutant"]), on=["cams_station_id", "pollutant"], how="left")
        else:
            f = f.assign(cams_raw=np.nan)
        f = f.merge(o, on=["station_id", "pollutant"], how="left")
        parts.append(f.assign(target_time_utc=stamp, issue_date=str(issue), slot=slot))
    if not parts:
        return pd.DataFrame(columns=PAIRED_COLUMNS)
    out = pd.concat(parts, ignore_index=True)[PAIRED_COLUMNS]
    return out.sort_values(["pollutant", "slot", "station_id"], kind="mergesort").reset_index(drop=True)


def cell_scores(target: dt.datetime, paired: pd.DataFrame, min_stations: int = MIN_STATIONS_PER_DAY) -> pd.DataFrame:
    """One row per pollutant and slot, including cells that could not be scored."""
    stamp = target.strftime("%Y-%m-%dT%H:%MZ")
    rows = []
    for slot, issue in issue_dates(target).items():
        for p in POLLUTANTS:
            g = paired[(paired["slot"] == slot) & (paired["pollutant"] == p)]
            row = dict.fromkeys(SCORE_COLUMNS, np.nan)
            row.update(target_time_utc=stamp, target_date=str(target.date()), issue_date=str(issue),
                       pollutant=p, slot=slot, n=0, n_benchmark_and_obs=0, n_raw=0)
            if g.empty:
                row["status"] = "no locked forecast"
                rows.append(row)
                continue
            bo = g.dropna(subset=["obs", "cams_mos"])
            c = bo.dropna(subset=["contender"])
            row["n_benchmark_and_obs"], row["n"] = len(bo), len(c)
            if len(c) < min_stations:
                row["status"] = "below floor"
                rows.append(row)
                continue
            eb, ek = c["cams_mos"] - c["obs"], c["contender"] - c["obs"]
            row.update(status="scored", mse_b=float((eb ** 2).mean()), mse_k=float((ek ** 2).mean()),
                       mae_b=float(eb.abs().mean()), mae_k=float(ek.abs().mean()),
                       win_share=float(((ek.abs() < eb.abs()) + 0.5 * (ek.abs() == eb.abs())).mean()))
            row["r_mse"] = float(normalised_differential(row["mse_b"], row["mse_k"]))
            row["r_mae"] = float(normalised_differential(row["mae_b"], row["mae_k"]))
            raw = c.dropna(subset=["cams_raw"])
            if len(raw):
                er = raw["cams_raw"] - raw["obs"]
                row.update(n_raw=len(raw), mse_raw=float((er ** 2).mean()), mae_raw=float(er.abs().mean()))
            rows.append(row)
    return pd.DataFrame(rows)[SCORE_COLUMNS]


COUNT_COLUMNS = ["target_time_utc", "country", "pollutant", "slot", "sampling_points"]


def country_counts(paired: pd.DataFrame, cells: pd.DataFrame) -> pd.DataFrame:
    """Sampling points in the comparison set of each scored cell, by country.

    The comparison set is the rows with an observation, a CAMS-MOS value and a
    contender forecast, in cells that were scored (protocol §7: the daily count of
    scored sampling points per country is shown on the board).  The country is the
    first two letters of the CAMS station code (EEA EoI code).
    """
    scored = cells.loc[cells["status"] == "scored", ["pollutant", "slot"]]
    c = paired.dropna(subset=["obs", "cams_mos", "contender"]).merge(scored, on=["pollutant", "slot"])
    if c.empty:
        return pd.DataFrame(columns=COUNT_COLUMNS)
    c = c.assign(country=c["cams_station_id"].astype(str).str[:2].str.upper())
    out = (c.groupby(["target_time_utc", "country", "pollutant", "slot"])["station_id"].nunique()
           .rename("sampling_points").reset_index())
    return out[COUNT_COLUMNS].sort_values(["country", "pollutant", "slot"], kind="mergesort").reset_index(drop=True)
