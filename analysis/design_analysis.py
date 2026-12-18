"""Design analysis for protocol draft v0, section 8.9.

Replays the station-hour residuals of the founding paper through the proposed
confidence sequences, as if 2025 had been monitored day by day, to see how
long each pollutant x slot cell would have needed before the interval for
30d-RBC against CAMS-MOS excluded zero.

Reads (never writes) the residual files under aqf/:
  paper_*  : primary design, validation year 2025     -> replayed
  paneu_*  : corroborating design, second half of 2024 -> used only to set the
             boundary's starting point m, so that m is not tuned on the
             replayed data.

Usage:  python analysis/design_analysis.py <residual_dir> <output_dir>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eaqf import confseq, scoring  # noqa: E402

POLL = {"no2": "NO2", "o3": "O3", "pm10": "PM10", "pm25": "PM2.5"}
SLOTS = ["A", "B", "C", "D"]
ALPHA = 0.05
N_CELLS = 16

# name: (transform of daily table -> x, scale c)
def _r(d):   return scoring.normalised_differential(d["mse_b"], d["mse_k"])
VARIANTS = {
    "A  normalised MSE diff, c=2":         (lambda d: _r(d), 2.0),
    "A' same, clipped at +-0.5, c=1":      (lambda d: np.clip(_r(d), -0.5, 0.5), 1.0),
    "A'' same, clipped at +-0.25, c=0.5":  (lambda d: np.clip(_r(d), -0.25, 0.25), 0.5),
    "D  station win share - 1/2, c=1":     (lambda d: d["win_share"].values - 0.5, 1.0),
    "C  normalised MSE diff, asymptotic":  (lambda d: _r(d), None),
    "C2 raw MSE diff, asymptotic":         (lambda d: (d["mse_b"] - d["mse_k"]).values, None),
}


def load_daily(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=["station_id", "target_time", "obs", "mos", "kf"])
    df = df.dropna(subset=["obs", "mos", "kf"])
    df["day"] = df["target_time"].dt.strftime("%Y-%m-%d")
    panel = df["station_id"].nunique()
    daily = scoring.daily_losses(df, "mos", "kf")   # protocol floor: 30 stations
    all_days = df["day"].nunique()
    pooled_gain = 100 * (1 - np.sqrt(((df.kf - df.obs) ** 2).mean() / ((df.mos - df.obs) ** 2).mean()))
    return daily, panel, all_days, pooled_gain


def first_exclusion(lo, hi):
    """First day from which the interval stays strictly on one side of zero."""
    out = (lo > 0) | (hi < 0)
    if not out[-1]:
        return None
    last_in = np.where(~out)[0]
    return 1 if len(last_in) == 0 else int(last_in[-1] + 2)


def main(resid_dir: str, out_dir: str):
    resid, out = Path(resid_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows, daily_all = [], {}
    for slug, poll in POLL.items():
        for slot in SLOTS:
            d25, panel, all_days, pooled = load_daily(resid / f"paper_{slug}_{slot}.parquet")
            d24, _, _, _ = load_daily(resid / f"paneu_{slug}_{slot}.parquet")
            daily_all[(poll, slot)] = d25
            day_gain = 100 * (1 - np.sqrt(d25["mse_k"].mean() / d25["mse_b"].mean()))
            for name, (f, c) in VARIANTS.items():
                x = np.asarray(f(d25), dtype=float)
                m = max(30 * float(np.var(f(d24))), 1e-6)       # ~30 days of 2024-H2 variance
                if c is None:
                    mean, lo, hi = confseq.asymptotic_confidence_sequence(x, alpha=ALPHA / N_CELLS)
                    lo[:20], hi[:20] = -np.inf, np.inf            # no claim in the first 20 days
                else:
                    mean, lo, hi = confseq.eb_confidence_sequence(x, c=c, alpha=ALPHA / N_CELLS, m=m)
                rows.append({
                    "share_days_abs_r_over_0.25": round(float(np.mean(np.abs(_r(d25)) > 0.25)), 3),
                    "share_days_abs_r_over_0.5": round(float(np.mean(np.abs(_r(d25)) > 0.5)), 3),
                    "pollutant": poll, "slot": slot, "variant": name,
                    "panel_stations": panel, "days_in_data": all_days, "days_scored": len(x),
                    "pooled_rmse_gain_pct": round(pooled, 2),
                    "daily_weighted_rmse_gain_pct": round(day_gain, 2),
                    "mean_x": round(float(mean[-1]), 4), "sd_x": round(float(np.std(x)), 4),
                    "share_days_x_positive": round(float(np.mean(x > 0)), 3),
                    "final_lo": round(float(lo[-1]), 4), "final_hi": round(float(hi[-1]), 4),
                    "first_day_excluding_zero": first_exclusion(lo, hi),
                    "m": round(m, 5),
                })
    cells = pd.DataFrame(rows)
    cells.to_csv(out / "design_analysis_cells.csv", index=False)

    # aggregate: equal-weighted mean over the cells available on a target day
    agg_rows = []
    for name, (f, c) in VARIANTS.items():
        series = [pd.Series(np.asarray(f(d), dtype=float), index=d.index) for d in daily_all.values()]
        mat = pd.concat(series, axis=1).sort_index()
        x = mat.mean(axis=1, skipna=True).values
        m = 30 * float(np.var(x[:60])) if len(x) > 60 else 0.01   # crude; see report
        if name.startswith("C2"):
            continue                                              # raw differences are not comparable across cells
        if c is None:
            mean, lo, hi = confseq.asymptotic_confidence_sequence(x, alpha=ALPHA)
            lo[:20], hi[:20] = -np.inf, np.inf
        else:
            mean, lo, hi = confseq.eb_confidence_sequence(x, c=c, alpha=ALPHA, m=max(m, 1e-6))
        agg_rows.append({"variant": name, "days_scored": len(x),
                         "mean_x": round(float(mean[-1]), 4), "sd_x": round(float(np.std(x)), 4),
                         "final_lo": round(float(lo[-1]), 4), "final_hi": round(float(hi[-1]), 4),
                         "first_day_excluding_zero": first_exclusion(lo, hi)})
    agg = pd.DataFrame(agg_rows)
    agg.to_csv(out / "design_analysis_aggregate.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(cells[cells.variant.str.startswith("A  ")][["pollutant","slot","panel_stations","days_scored","pooled_rmse_gain_pct","daily_weighted_rmse_gain_pct","mean_x","sd_x","share_days_x_positive","final_lo","final_hi","first_day_excluding_zero"]].to_string(index=False))
    print(cells[cells.variant.str.startswith("A  ")][["pollutant","slot","days_in_data","days_scored","share_days_abs_r_over_0.25","share_days_abs_r_over_0.5"]].to_string(index=False))
    cells["first_day_excluding_zero"] = cells["first_day_excluding_zero"].fillna(-1).astype(int)
    piv = cells.pivot_table(index=["pollutant","slot"], columns="variant", values="first_day_excluding_zero", aggfunc="first")
    print(piv.to_string())
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
