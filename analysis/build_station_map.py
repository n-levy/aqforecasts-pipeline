"""Build data/station_map.csv from the research project's station metadata.

Reads (never writes) the metadata table of the founding paper and keeps, for
the four scored pollutants, the link sampling point -> station EoI code.  The
EoI code is the station identifier used in the CAMS station files.

Usage: python analysis/build_station_map.py <metadata.csv> [<residual dir>]
With a residual directory it also checks that every sampling point of the
paper's panels is in the table.
"""
import glob
import sys
from pathlib import Path

import pandas as pd

NAMES = {"NO2": "no2", "O3": "o3", "PM10": "pm10", "PM2.5": "pm25"}
OUT = Path(__file__).resolve().parent.parent / "data" / "station_map.csv"

meta = pd.read_csv(sys.argv[1], low_memory=False)
m = meta[meta["eea_aq_air pollutant"].isin(NAMES)].copy()
out = pd.DataFrame({
    "station_id": m["eea_aq_sampling point id"].astype(str),
    "pollutant": m["eea_aq_air pollutant"].map(NAMES),
    "cams_station_id": m["eea_aq_air quality station eoi code"].astype(str),
    "country": m["country_code"].astype(str),
    "latitude": m["eea_aq_latitude"].round(5),
    "longitude": m["eea_aq_longitude"].round(5),
    "station_area": m["eea_aq_air quality station area"],
    "station_type": m["eea_aq_air quality station type"],
}).drop_duplicates(["station_id", "pollutant"]).sort_values(["pollutant", "country", "station_id"])
OUT.parent.mkdir(exist_ok=True)
out.to_csv(OUT, index=False)
print(len(out), "rows ->", OUT)
print(out.groupby("pollutant")["station_id"].nunique().to_dict())

if len(sys.argv) > 2:
    for p in NAMES.values():
        ids = set()
        for f in glob.glob(f"{sys.argv[2]}/*_{p}_*.parquet"):
            ids |= set(pd.read_parquet(f, columns=["station_id"])["station_id"].unique())
        have = set(out.loc[out["pollutant"] == p, "station_id"])
        print(p, "panel sampling points:", len(ids), "missing from map:", len(ids - have))
