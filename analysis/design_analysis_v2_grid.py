"""Grid over block length and clip for the aggregate comparison (15 Nov 2026).
For each setting: detection day in the 2025 replay, detection within each half
of 2025 alone, and the simulated probability that a contender with no long-run
advantage and the observed persistence earns a label.
Usage: python analysis/design_analysis_v2_grid.py <residual_dir> <output_dir>
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from eaqf import confseq, scoring
res, out = Path(sys.argv[1]), Path(sys.argv[2])
POLL = {"no2": "NO2", "o3": "O3", "pm10": "PM10", "pm25": "PM2.5"}
def daily_r(design, slug, slot):
    df = pd.read_parquet(res / f"{design}_{slug}_{slot}.parquet", columns=["station_id","target_time","obs","mos","kf"]).dropna()
    df["day"] = df["target_time"].dt.strftime("%Y-%m-%d"); d = scoring.daily_losses(df, "mos", "kf")
    return pd.Series(scoring.normalised_differential(d["mse_b"], d["mse_k"]), index=pd.to_datetime(d.index))
def agg(design):
    return pd.concat([daily_r(design, g, s).clip(-0.25, 0.25) for g in POLL for s in "ABCD"], axis=1).mean(axis=1).sort_index()
a25, a24 = agg("paper"), agg("paneu")
def blk(s, L):
    if L == 1: return s.values
    b = ((s.index - s.index.min().normalize()).days // L); g = s.groupby(b); return g.mean()[g.size() >= (L + 1) // 2].values
def first(e): 
    w = np.where(e >= 20)[0]; return int(w[0] + 1) if len(w) else -1
def sim(phi, sd, L, k, n_days, reps=2000, seed=5):
    rng = np.random.default_rng(seed); hit = 0
    for _ in range(reps):
        e = rng.normal(0, sd * np.sqrt(1 - phi ** 2), n_days); x = np.zeros(n_days); x[0] = rng.normal(0, sd)
        for i in range(1, n_days): x[i] = phi * x[i - 1] + e[i]
        if L > 1: x = x[: (n_days // L) * L].reshape(-1, L).mean(1)
        hit += confseq.eprocess_improvement(np.clip(x, -k, k), c=2 * k).max() >= 20
    return hit / reps
phi = float(np.corrcoef(a25.values[:-1], a25.values[1:])[0, 1]); sd = float(a25.std())
rows = []
for L in (1, 3, 7, 14):
    x24, x25 = blk(a24, L), blk(a25, L)
    for k in (0.08, 0.10, 0.15, 0.20, 0.25):
        x = np.clip(x25, -k, k); h = len(x) // 2
        d = lambda v: (first(confseq.eprocess_improvement(v, c=2 * k)) * L if first(confseq.eprocess_improvement(v, c=2 * k)) > 0 else -1)
        rows.append({"block_days": L, "clip": k, "share_2024H2_beyond_clip": round(float(np.mean(np.abs(x24) > k)), 2),
                     "share_2025_beyond_clip": round(float(np.mean(np.abs(x25) > k)), 2), "mean_clipped": round(float(x.mean()), 4),
                     "detect_day_2025": d(x), "detect_day_H1_alone": d(x[:h]), "detect_day_H2_alone": d(x[h:]),
                     "P_false_1y": round(sim(phi, sd, L, k, 365), 4), "P_false_3y": round(sim(phi, sd, L, k, 1095, reps=1200), 4)})
t = pd.DataFrame(rows); t.to_csv(out / "v2_grid.csv", index=False)
pd.set_option("display.width", 250); print(f"daily aggregate: lag-1 autocorrelation {phi:.2f}, sd {sd:.3f}"); print(t.to_string(index=False))
