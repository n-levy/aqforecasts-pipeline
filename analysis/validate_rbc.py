"""Check the reimplemented 30d-RBC against the values stored with the paper.

The residual files hold, per validation station-hour of 2025: obs, mos and kf
(the paper's 30d-RBC forecast).  For records whose 30-day window lies entirely
inside 2025, the correction can be recomputed from the file alone and compared.
Usage: python analysis/validate_rbc.py <residual_dir> <output_dir>
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eaqf import correctors
res, out = Path(sys.argv[1]), Path(sys.argv[2])
rows = []
for slug in ("no2", "o3", "pm10", "pm25"):
    for slot in "ABCD":
        df = pd.read_parquet(res / f"paper_{slug}_{slot}.parquet", columns=["station_id", "target_time", "obs", "mos", "kf"]).dropna()
        cut = df["target_time"].min() + pd.Timedelta(days=33)          # window fully inside the file
        tgt = df[df["target_time"] >= cut]
        bias = correctors.rolling_bias(df, tgt)
        paper = (tgt["kf"] - tgt["mos"]).to_numpy()
        ok = ~np.isnan(bias)
        diff = np.abs(bias[ok] - paper[ok])
        rows.append({"cell": f"{slug}_{slot}", "records_compared": int(ok.sum()), "empty_windows": int((~ok).sum()),
                     "max_abs_diff": float(diff.max()), "share_within_1e-9": float(np.mean(diff < 1e-9))})
t = pd.DataFrame(rows); t.to_csv(out / "validate_rbc.csv", index=False)
pd.set_option("display.width", 200); print(t.to_string(index=False))
print("TOTAL compared:", t.records_compared.sum(), " worst max_abs_diff:", t.max_abs_diff.max(), " min share exact:", t["share_within_1e-9"].min())
