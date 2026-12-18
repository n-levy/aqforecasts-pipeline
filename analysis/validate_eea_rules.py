"""Compare the fixed live quality rules with the observations used in the paper.

For countries whose raw 2025 EEA files are available locally, normalise the
raw records with eaqf.capture_eea and compare, station-hour by station-hour,
with the observation stored in the paper's residual files.
Usage: python analysis/validate_eea_rules.py <aqf root>
"""
import os
import sys

import pandas as pd

from eaqf.capture_eea import attach_cams_station, load_station_map, normalise

A = sys.argv[1].rstrip("/") + "/"
R = A + "02_train_and_evaluate/five_methods_v1/data/station_hour_residuals_20261010/"
rows = []
for src, ccs in [("2025_e1a_refresh_20260829", ["LU", "DK", "HU", "SE"]), ("2025_ds2_topup_20260829", ["EE", "SK"])]:
    for cc in ccs:
        raw = pd.read_parquet(A + f"01_gather_data/01_eea_aq_data/data/all_hours/{src}/{cc}.parquet")
        if "AggType" not in raw:
            raw["AggType"] = "hour"
        mp = attach_cams_station(normalise(raw), load_station_map())
        res = []
        for p in ["no2", "o3", "pm10", "pm25"]:
            for s in "ABCD":
                d = pd.read_parquet(R + f"paper_{p}_{s}.parquet", columns=["station_id", "target_time", "obs"])
                d = d[d.station_id.isin(mp.station_id)].assign(pollutant=p)
                res.append(d)
        d = pd.concat(res).drop_duplicates(["station_id", "pollutant", "target_time"])
        d["target_time"] = d["target_time"].astype("datetime64[ns, UTC]")
        j = d.merge(mp, on=["station_id", "pollutant", "target_time"], how="left", suffixes=("_paper", ""))
        diff = (j.obs - j.obs_paper).abs()
        # the other direction: hours the live rules keep but the paper dropped
        k = mp[mp.station_id.isin(d.station_id) & mp.target_time.dt.hour.isin([0, 16])
               & (mp.target_time >= d.target_time.min()) & (mp.target_time <= d.target_time.max())]
        extra = k.merge(d, on=["station_id", "pollutant", "target_time"], how="left", suffixes=("", "_paper"))
        rows.append(dict(source=src[5:8], country=cc, paper_rows=len(j), found=int(j.obs.notna().sum()),
                         equal=int((diff < 1e-4).sum()), max_diff=float(diff.max()) if len(j) else None,
                         live_rows=len(k), live_not_in_paper=int(extra.obs_paper.isna().sum())))
out = pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_csv(os.path.join(os.path.dirname(__file__), "output", "validate_eea_rules.csv"), index=False)
