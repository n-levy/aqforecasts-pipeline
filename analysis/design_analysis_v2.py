"""Design analysis v2 (15 Nov 2026): the unit of the live sequence.

Question: daily differentials are serially correlated (lag-1 about 0.5).  The
confidence sequence and e-process stay valid for the running average of
CONDITIONAL means, but that quantity wanders with the persistence, so a
contender with no long-run advantage can still cross the threshold.  Does
averaging over non-overlapping blocks of days fix this, and what does it cost?

Parameters are set on the second half of 2024 (corroborating design) and the
replay is on 2025 (primary design).

Usage: python analysis/design_analysis_v2.py <residual_dir> <output_dir>
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eaqf import confseq, scoring

POLL = {"no2": "NO2", "o3": "O3", "pm10": "PM10", "pm25": "PM2.5"}; SLOTS = "ABCD"
res, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
ALPHA = 0.05

def daily_r(design, slug, slot):
    df = pd.read_parquet(res / f"{design}_{slug}_{slot}.parquet", columns=["station_id","target_time","obs","mos","kf"]).dropna()
    df["day"] = df["target_time"].dt.strftime("%Y-%m-%d")
    d = scoring.daily_losses(df, "mos", "kf")
    return pd.Series(scoring.normalised_differential(d["mse_b"], d["mse_k"]), index=pd.to_datetime(d.index))

def blocks(series, L, clip_daily=0.25):
    """Mean of clipped daily values over consecutive calendar blocks of L days (at least half the days scored)."""
    s = series.clip(-clip_daily, clip_daily)
    if L == 1: return s
    start = s.index.min().normalize()
    b = ((s.index - start).days // L)
    g = s.groupby(b)
    m = g.mean()[g.size() >= (L + 1) // 2]
    return m

def acf1(x):
    x = np.asarray(x); return float(np.corrcoef(x[:-1], x[1:])[0, 1]) if len(x) > 3 else np.nan

def first_cross(e, thr):
    w = np.where(e >= thr)[0]; return int(w[0] + 1) if len(w) else -1

def clip_rule(x_prior):
    """Declared rule: twice the 95th percentile of |block value| in the prior period, rounded up to 0.01."""
    return float(np.ceil(2 * np.quantile(np.abs(x_prior), 0.95) * 100) / 100)

cells25 = {(p, s): daily_r("paper", g, s) for g, p in POLL.items() for s in SLOTS}
cells24 = {(p, s): daily_r("paneu", g, s) for g, p in POLL.items() for s in SLOTS}
agg25 = pd.concat([c.clip(-0.25, 0.25) for c in cells25.values()], axis=1).mean(axis=1).sort_index()
agg24 = pd.concat([c.clip(-0.25, 0.25) for c in cells24.values()], axis=1).mean(axis=1).sort_index()

rows = []
for L in (1, 7, 14):
    a24, a25 = blocks(agg24, L), blocks(agg25, L)
    k = clip_rule(a24.values); c = 2 * k
    x = np.clip(a25.values, -k, k)
    e = confseq.eprocess_improvement(x, c=c)
    _, lo, hi = confseq.eb_confidence_sequence(x, c=c, alpha=ALPHA, m=max(30 / L * float(np.var(np.clip(a24.values, -k, k))), 1e-8))
    h1 = x[: len(x) // 2]; h2 = x[len(x) // 2:]
    rows.append({"series": "aggregate", "block_days": L, "n_2025": len(x), "clip": k,
                 "share_clipped_2025": round(float(np.mean(np.abs(a25.values) > k)), 3),
                 "mean": round(float(x.mean()), 4), "sd": round(float(x.std()), 4),
                 "acf1_2024H2": round(acf1(a24.values), 2), "acf1_2025": round(acf1(a25.values), 2),
                 "eproc_first_block_ge_20": first_cross(e, 1 / ALPHA),
                 "eproc_first_day_ge_20": (first_cross(e, 1 / ALPHA) * L if first_cross(e, 1 / ALPHA) > 0 else -1),
                 "cs_two_sided_final": (round(float(lo[-1]), 4), round(float(hi[-1]), 4)),
                 "first_half_alone_day": (first_cross(confseq.eprocess_improvement(h1, c=c), 20) * L if first_cross(confseq.eprocess_improvement(h1, c=c), 20) > 0 else -1),
                 "second_half_alone_day": (first_cross(confseq.eprocess_improvement(h2, c=c), 20) * L if first_cross(confseq.eprocess_improvement(h2, c=c), 20) > 0 else -1)})
agg = pd.DataFrame(rows); agg.to_csv(out / "v2_aggregate.csv", index=False)

# cells with e-BH, for each block length
crow = []
for L in (1, 7, 14):
    es, keys, n = [], [], None
    for key in cells25:
        b24, b25 = blocks(cells24[key], L), blocks(cells25[key], L)
        k = clip_rule(b24.values); x = np.clip(b25.values, -k, k)
        e = confseq.eprocess_improvement(x, c=2 * k)
        es.append(pd.Series(e, index=b25.index if L == 1 else range(len(e)))); keys.append((key, k, acf1(b25.values)))
    if L == 1:
        E = pd.concat(es, axis=1).sort_index().ffill().fillna(1.0).values
    else:
        m = min(len(e) for e in es); E = np.column_stack([e.values[:m] for e in es])
    rej = np.array([confseq.e_bh(E[t], ALPHA) for t in range(E.shape[0])])
    for j, (key, k, a) in enumerate(keys):
        r = rej[:, j]; stay = -1
        if r[-1]:
            w = np.where(~r)[0]; stay = (1 if len(w) == 0 else int(w[-1] + 2)) * L
        crow.append({"pollutant": key[0], "slot": key[1], "block_days": L, "clip": k, "acf1_2025": round(a, 2),
                     "ebh_flagged_from_day": stay, "final_e": float(f"{E[-1, j]:.3g}")})
cells = pd.DataFrame(crow); cells.to_csv(out / "v2_cells.csv", index=False)

# false-label rate for a contender with NO long-run advantage, persistence as observed
def sim(phi, sd, L, k, n_days=365, reps=3000, seed=11):
    rng = np.random.default_rng(seed); hit = 0
    for _ in range(reps):
        e = rng.normal(0, sd * np.sqrt(1 - phi ** 2), n_days); x = np.zeros(n_days); x[0] = rng.normal(0, sd)
        for i in range(1, n_days): x[i] = phi * x[i - 1] + e[i]
        if L > 1: x = x[: (n_days // L) * L].reshape(-1, L).mean(1)
        hit += confseq.eprocess_improvement(np.clip(x, -k, k), c=2 * k).max() >= 20
    return hit / reps
srow = []
sd_day = float(agg25.std()); phi = acf1(agg25.values)
for L in (1, 7, 14):
    k = float(agg.loc[agg.block_days == L, "clip"].iloc[0])
    for years in (1, 3):
        srow.append({"block_days": L, "clip": k, "years": years, "phi_daily": round(phi, 2), "sd_daily": round(sd_day, 3),
                     "P_false_label": round(sim(phi, sd_day, L, k, 365 * years), 4),
                     "P_false_label_phi0.8": round(sim(0.8, sd_day, L, k, 365 * years, reps=1500), 4)})
simt = pd.DataFrame(srow); simt.to_csv(out / "v2_false_label.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(agg.to_string(index=False)); print()
print(cells.pivot_table(index=["pollutant","slot"], columns="block_days", values="ebh_flagged_from_day").astype(int).to_string()); print()
print(cells.pivot_table(index=["pollutant","slot"], columns="block_days", values="acf1_2025").to_string()); print()
print(simt.to_string(index=False))
