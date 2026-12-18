"""The board: everything shown about the live comparison, computed from the
stored cell scores (protocol draft v1, sections 8 and 9).

Daily value of a cell: r = (MSE_b - MSE_k) / (MSE_b + MSE_k) on its target day.
Weekly block of a cell: mean of r over the scored days of a Monday-to-Sunday
week (UTC, by target date), counted with at least four scored days, clipped at
+-0.15.  Aggregate block: equal-weighted mean over the cells with a counted
block.  Only completed weeks enter: a week is used once every target time in it
has had its scoring run, so a block value never changes after it is first used.

Label test: mixture e-process on the aggregate blocks, threshold 20.
Interval: empirical-Bernstein confidence sequence, 95 %.
Cells: the same per cell, with e-BH at 5 %.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from . import confseq, score
from .scoring import MIN_DAYS_PER_WEEK, WEEKLY_CLIP, weekly_blocks

C = 2 * WEEKLY_CLIP            # width of the range of a block value
ALPHA = 0.05
THRESHOLD = 1 / ALPHA
# Starting points of the stitched boundary [proposed]: 30/7 times the variance
# of weekly block values in the paper's 2025 evaluation (aggregate 0.001296,
# median cell 0.002051).  Fixed here; not to be changed after the first locked day.
M_AGGREGATE = 0.0056
M_CELL = 0.0088
CELLS = [f"{p}_{s}" for p in score.POLLUTANTS for s in "ABCD"]


def last_complete_week_end(now: dt.datetime) -> dt.date:
    """The Sunday ending the most recent week whose last target (Sunday 16 UTC)
    is at least WAIT_HOURS old.  One further hour is allowed for the scoring run."""
    cutoff = (now - dt.timedelta(hours=score.WAIT_HOURS + 1)).replace(tzinfo=None)
    d = cutoff.date()
    sunday = d - dt.timedelta(days=(d.weekday() + 1) % 7)
    if dt.datetime.combine(sunday, dt.time(16)) > cutoff:
        sunday -= dt.timedelta(days=7)
    return sunday


def _f(x, nd=5):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), nd)


def _sequence(x: pd.Series, m: float) -> dict:
    if len(x) == 0:
        return {"weeks": 0, "series": []}
    mean, lo, hi = confseq.eb_confidence_sequence(x.values, c=C, alpha=ALPHA, m=m)
    lo, hi = np.maximum(lo, -WEEKLY_CLIP), np.minimum(hi, WEEKLY_CLIP)   # the quantity lies in the clip range
    e = confseq.eprocess_improvement(x.values, c=C)
    reached = np.flatnonzero(np.maximum.accumulate(e) >= THRESHOLD)
    return {
        "weeks": int(len(x)), "mean": _f(mean[-1]), "lower": _f(lo[-1]), "upper": _f(hi[-1]),
        "e_value": _f(e[-1], 4), "e_value_max": _f(e.max(), 4),
        "threshold_reached": bool(len(reached)),
        "threshold_first_reached_week": str(x.index[reached[0]].date()) if len(reached) else None,
        "series": [{"week_start": str(w.date()), "x": _f(v), "mean": _f(a), "lower": _f(l), "upper": _f(u), "e_value": _f(ev, 4)}
                   for w, v, a, l, u, ev in zip(x.index, x.values, mean, lo, hi, e)],
    }


def compute(scores: pd.DataFrame, now: dt.datetime) -> dict:
    """scores: concatenated cell-score rows (score.SCORE_COLUMNS)."""
    end = last_complete_week_end(now)
    s = scores.copy()
    s["cell"] = s["pollutant"] + "_" + s["slot"]
    s["target_date"] = pd.to_datetime(s["target_date"])
    s = s.drop_duplicates(["cell", "target_date"])
    done = s[s["target_date"] <= pd.Timestamp(end)]
    blocks, cells = {}, {}
    for cell in CELLS:
        g = s[s["cell"] == cell]
        sc = g[g["status"] == "scored"]
        gd = done[(done["cell"] == cell) & (done["status"] == "scored")]
        x = weekly_blocks(gd.set_index("target_date")["r_mse"], MIN_DAYS_PER_WEEK, WEEKLY_CLIP) if len(gd) else pd.Series(dtype=float)
        blocks[cell] = x
        rm_b, rm_k = np.sqrt(sc["mse_b"]).mean(), np.sqrt(sc["mse_k"]).mean()
        cells[cell] = {
            "days_scored": int(len(sc)), "days_below_floor": int((g["status"] == "below floor").sum()),
            "days_no_locked_forecast": int((g["status"] == "no locked forecast").sum()),
            "mean_sampling_points": _f(sc["n"].mean(), 1) if len(sc) else None,
            "share_benchmark_rows_with_contender": _f(sc["n"].sum() / sc["n_benchmark_and_obs"].sum(), 4) if len(sc) else None,
            "rmse_benchmark": _f(rm_b, 3), "rmse_contender": _f(rm_k, 3),
            "rmse_raw": _f(np.sqrt(sc["mse_raw"]).mean(), 3),
            "mae_benchmark": _f(sc["mae_b"].mean(), 3), "mae_contender": _f(sc["mae_k"].mean(), 3),
            "rmse_reduction": _f(1 - rm_k / rm_b, 4) if len(sc) and rm_b > 0 else None,
            "sequence": _sequence(x, M_CELL),
        }
    e_cells = np.array([cells[c]["sequence"].get("e_value") or 0.0 for c in CELLS])
    flagged = confseq.e_bh(e_cells, ALPHA)
    for c, f in zip(CELLS, flagged):
        cells[c]["e_bh_discovery"] = bool(f)
    w = pd.DataFrame(blocks)
    agg, counts = w.mean(axis=1, skipna=True).dropna().sort_index(), w.notna().sum(axis=1)
    aggregate = _sequence(agg, M_AGGREGATE)
    for row in aggregate["series"]:
        row["cells"] = int(counts[pd.Timestamp(row["week_start"])])
    dates = s.loc[s["status"] == "scored", "target_date"]
    return {
        "generated_utc": now.replace(tzinfo=None).isoformat(timespec="minutes") + "Z",
        "benchmark": "CAMS-MOS", "contender": "PR30", "reference": "CAMS raw ensemble (station values)",
        "first_target_date": str(dates.min().date()) if len(dates) else None,
        "last_target_date": str(dates.max().date()) if len(dates) else None,
        "weeks_complete_through": str(end),
        "parameters": {"alpha": ALPHA, "e_threshold": THRESHOLD, "clip": WEEKLY_CLIP, "c": C,
                       "min_days_per_week": MIN_DAYS_PER_WEEK, "m_aggregate": M_AGGREGATE, "m_cell": M_CELL,
                       "lambda_fractions": list(confseq.LAMBDA_FRACTIONS)},
        "label_verified_improvement": bool(aggregate.get("threshold_reached", False)),
        "aggregate": aggregate,
        "cells": cells,
        "daily": daily_rows(s),
    }


def daily_rows(s: pd.DataFrame) -> dict:
    """Scored cell-days for the site's period explorer, as compact columns:
    target date, cell, sampling points, daily RMSE of CAMS-MOS and of the contender
    (square roots of the daily MSEs) and the daily relative difference r_mse."""
    d = s[s["status"] == "scored"].sort_values(["target_date", "cell"])
    return {"date": [str(x.date()) for x in d["target_date"]], "cell": d["cell"].tolist(),
            "n": [int(x) for x in d["n"]],
            "rmse_b": [_f(x, 4) for x in np.sqrt(d["mse_b"].astype(float))],
            "rmse_k": [_f(x, 4) for x in np.sqrt(d["mse_k"].astype(float))],
            "r": [_f(x, 5) for x in d["r_mse"].astype(float)]}


def country_summary(counts: pd.DataFrame | None) -> list:
    """Scored sampling points per target time and country, from the counts_<target>.csv files.

    For each pollutant the larger of its two slots is taken (the same sampling
    point usually appears in both), and the pollutants are added: the result is
    the number of sampling-point and pollutant pairs compared at that time.
    """
    if counts is None or counts.empty:
        return []
    per_pollutant = counts.groupby(["target_time_utc", "country", "pollutant"])["sampling_points"].max()
    total = per_pollutant.groupby(level=["target_time_utc", "country"]).sum()
    return [{"target_time_utc": t, "country": c, "sampling_points": int(n)}
            for (t, c), n in total.sort_index().items()]


def lock_summary(locks: dict, today: dt.date, partial=()) -> dict:
    """locks: issue date -> time the bucket received its manifest (UTC, aware).

    Counts, from the first issue day with any lock to yesterday, the days locked
    before the 14:00 UTC deadline, locked late, and not locked, and the current
    run of consecutive on-time days ending yesterday or today.  `partial`: issue
    dates whose manifest says "partial": true (a slot missing; it is not scored);
    they count as locked on time or late like any other day and are also counted
    separately.
    """
    from .lock_day import deadline

    if not locks:
        return {"first_issue_day": None, "on_time": 0, "late": 0, "missing": 0, "partial": 0, "on_time_streak": 0, "days": []}
    first = min(locks)
    days, d = [], first
    while d <= today:
        t = locks.get(d)
        status = "missing" if t is None else ("on time" if t <= deadline(d) else "late")
        if not (d == today and status == "missing"):        # today may still be locked
            days.append({"issue_date": str(d), "status": status,
                         "manifest_written_utc": t.isoformat(timespec="minutes") if t else None,
                         "partial": d in partial})
        d += dt.timedelta(days=1)
    streak = 0
    for row in reversed(days):
        if row["status"] != "on time":
            break
        streak += 1
    count = {k: sum(r["status"] == k for r in days) for k in ("on time", "late", "missing")}
    return {"first_issue_day": str(first), "on_time": count["on time"], "late": count["late"],
            "missing": count["missing"], "partial": sum(r["partial"] for r in days),
            "on_time_streak": streak, "days": days}
