"""Follow-up checks requested on 14 Nov 2026.

1. Station coverage per day, and the effect of dropping the coverage rule.
2. Detection days at cell-level alpha from 0.05/16 (Bonferroni) to 0.05
   (what an FDR procedure allows when every cell is non-null).
3. Station-clustered vs day-block bootstrap for the paper's RMSE gain:
   does dependence between stations on the same day matter?

Usage: python analysis/followup_2026-11-14.py <residual_dir> <output_dir>
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eaqf import confseq, scoring

POLL = {"no2": "NO2", "o3": "O3", "pm10": "PM10", "pm25": "PM2.5"}; SLOTS = "ABCD"
res, out = Path(sys.argv[1]), Path(sys.argv[2])
rng = np.random.default_rng(20261114)

def load(design, slug, slot):
    df = pd.read_parquet(res / f"{design}_{slug}_{slot}.parquet", columns=["station_id","target_time","obs","mos","kf"]).dropna()
    df["day"] = df["target_time"].dt.strftime("%Y-%m-%d"); return df

def first_excl(lo, hi):
    o = (lo > 0) | (hi < 0)
    if not o[-1]: return -1
    w = np.where(~o)[0]; return 1 if len(w) == 0 else int(w[-1] + 2)

def clip_r(d, k=0.25): return np.clip(scoring.normalised_differential(d["mse_b"], d["mse_k"]), -k, k)

def gain(sb, sk): return 100 * (1 - np.sqrt(sk / sb))

cov, det, boot = [], [], []
for slug, poll in POLL.items():
    for slot in SLOTS:
        df = load("paper", slug, slot); d24 = load("paneu", slug, slot)
        n = df.groupby("day").size(); month = pd.Series(n.index.str[5:7], index=n.index)
        cov.append({"pollutant": poll, "slot": slot, "panel": df.station_id.nunique(), "days": len(n),
                    "days_lt_30": int((n < 30).sum()), "days_lt_100": int((n < 100).sum()),
                    "median_winter_DJF": int(n[month.isin(["12","01","02"])].median()),
                    "median_summer_JJA": int(n[month.isin(["06","07","08"])].median())})
        # detection under different coverage floors and alphas
        for floor_name, floor in [("half panel", int(np.ceil(df.station_id.nunique()/2))), ("30 stations", 30), ("none", 1)]:
            d = scoring.daily_losses(df, "mos", "kf", min_stations=floor)
            dd = scoring.daily_losses(d24, "mos", "kf", min_stations=floor)
            x = clip_r(d); m = max(30 * float(np.var(clip_r(dd))), 1e-6)
            row = {"pollutant": poll, "slot": slot, "floor": floor_name, "days_scored": len(x), "mean_x": round(float(x.mean()), 4)}
            for a_name, a in [("bonf_0.05/16", 0.05/16), ("0.05*4/16", 0.05/4), ("unadj_0.05", 0.05)]:
                _, lo, hi = confseq.eb_confidence_sequence(x, c=0.5, alpha=a, m=m)
                row[a_name] = first_excl(lo, hi)
            det.append(row)
        # bootstrap comparison on the pooled RMSE gain
        df["se_b"] = (df.mos - df.obs) ** 2; df["se_k"] = (df.kf - df.obs) ** 2
        st = df.groupby("station_id")[["se_b","se_k"]].sum().values
        dy = df.groupby("day")[["se_b","se_k"]].sum().sort_index().values
        point = gain(st[:,0].sum(), st[:,1].sum())
        B = 1000
        idx = rng.integers(0, len(st), (B, len(st))); g_st = gain(st[idx,0].sum(1), st[idx,1].sum(1))
        def block_boot(L):
            nb = int(np.ceil(len(dy) / L)); starts = rng.integers(0, len(dy) - L + 1, (B, nb))
            ii = (starts[:, :, None] + np.arange(L)[None, None, :]).reshape(B, -1)[:, :len(dy)]
            return gain(dy[ii,0].sum(1), dy[ii,1].sum(1))
        g_d1, g_d7, g_d14 = block_boot(1), block_boot(7), block_boot(14)
        q = lambda g: (round(float(np.percentile(g, 2.5)), 2), round(float(np.percentile(g, 97.5)), 2))
        boot.append({"pollutant": poll, "slot": slot, "gain": round(float(point), 2),
                     "se_station": round(float(g_st.std()), 3), "se_day": round(float(g_d1.std()), 3),
                     "se_block7": round(float(g_d7.std()), 3), "se_block14": round(float(g_d14.std()), 3),
                     "ci_station": q(g_st), "ci_block14": q(g_d14),
                     "se_twoway_approx": round(float(np.sqrt(g_st.var() + g_d14.var())), 3)})
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
for name, rows in [("coverage", cov), ("detection", det), ("bootstrap", boot)]:
    t = pd.DataFrame(rows); t.to_csv(out / f"followup_{name}.csv", index=False); print(name.upper()); print(t.to_string(index=False)); print()
