"""Option B (not enabled): RAW at lock time, so that G can be locked on its issue day.

One extra Atmosphere Data Store request per issue day for the gridded CAMS regional ensemble
(`cams-europe-air-quality-forecasts`, ensemble, surface, 00 UTC run) restricted to what G needs: NO2, O3, PM10, PM2.5
at lead hours 16, 24, 40 and 48. RAW per station = the paper's 40 km neighbourhood mean, weights exp(-d / 20 km),
computed exactly as the archive collector does: `paper_neighbourhoods` and `raw40_stats` below are copies of
aqforecasts-archive arch/cams_europe.py (commit 5fdf317), `eaqf/paper_spatial` is a byte-identical copy of
arch/paper_spatial (the paper's spatial code; SOURCE_SHA256.txt), `data/archive_stations_v1.csv` a byte-identical
copy of the archive's data/stations_v1.csv, `eaqf/archive_grid.py` a byte-identical copy of arch/grid.py (used only
for the archive's row filter: a station is kept where its bilinear value is finite). `lead_hours` and `open_zip` are
copied from arch/cams_europe.py.

Output: one row per CAMS station (EoI code), pollutant and lead: cams_station_id, pollutant, issue_time, lead,
raw_mean, raw_max, raw_std; written as raw40_<day>.csv.gz (reproducible gzip; values are float32 written with 9
significant digits, which round-trips float32 exactly, so `read_raw40` returns the archive's own float32 values) and
locked with the day. The downloaded grid file is not kept; its SHA-256 and size go into the lock manifest.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import os
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import archive_grid, locking, paper_spatial

DATASET = "cams-europe-air-quality-forecasts"
VARIABLES = {"nitrogen_dioxide": ("no2_conc", "no2"), "ozone": ("o3_conc", "o3"),
             "particulate_matter_10um": ("pm10_conc", "pm10"), "particulate_matter_2.5um": ("pm2p5_conc", "pm25")}
LEADS = [16, 24, 40, 48]
POLLUTANTS = [name for _, name in VARIABLES.values()]
RAW40_COLUMNS = ["cams_station_id", "pollutant", "issue_time", "lead", "raw_mean", "raw_max", "raw_std"]
RAW_RADIUS_KM, RAW_LAMBDA_KM = 40.0, 20.0
STATIONS = Path(__file__).resolve().parents[1] / "data" / "archive_stations_v1.csv"
_NEIGHBOURHOODS: dict = {}


def build_request(day: dt.date) -> dict:
    """The archive's request (arch/cams_europe.build_request) restricted to four pollutants and G's four leads."""
    return {"variable": list(VARIABLES), "model": ["ensemble"], "level": ["0"], "date": [f"{day}/{day}"],
            "type": ["forecast"], "time": ["00:00"], "leadtime_hour": [str(h) for h in LEADS], "data_format": "netcdf_zip"}


def load_stations(path: Path = STATIONS) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"station_key": str})


def paper_neighbourhoods(grid_lat, grid_lon, stations: pd.DataFrame) -> list:
    key = (len(grid_lat), len(grid_lon), float(grid_lat[0]), float(grid_lon[0]), len(stations))
    if key not in _NEIGHBOURHOODS:
        arr = stations[["station_key", "latitude", "longitude"]].to_numpy()
        nb = paper_spatial.build_station_grid_neighborhoods(arr, np.asarray(grid_lat), np.asarray(grid_lon), RAW_RADIUS_KM)
        _NEIGHBOURHOODS[key] = [nb[str(k)] for k in stations["station_key"]]
    return _NEIGHBOURHOODS[key]


def raw40_stats(field: np.ndarray, neighbourhoods: list) -> np.ndarray:
    """(weighted mean, max, weighted std) per station: the paper's raw_mean, raw_max, raw_std."""
    return np.array([paper_spatial.summarize_grid_values(field, nb, RAW_LAMBDA_KM) for nb in neighbourhoods],
                    dtype=float).reshape(-1, 3)


def lead_hours(t) -> np.ndarray:
    v = np.asarray(t.values)
    if np.issubdtype(v.dtype, np.timedelta64):
        h = v / np.timedelta64(1, "h")
    elif str(t.attrs.get("units", "")).strip().lower() in ("hours", "hour", "h"):
        h = v.astype("float64")
    else:
        raise ValueError(f"time axis neither timedelta nor hours: dtype {v.dtype}, units {t.attrs.get('units')!r}")
    leads = np.round(h).astype(int)
    if len(set(leads)) != len(leads) or not set(leads) <= set(LEADS):
        raise ValueError(f"unexpected lead hours {sorted(leads)}")
    return leads


def open_zip(path: Path, work: Path):
    import xarray as xr

    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if n.endswith(".nc")]
        z.extractall(work, members=names)
    datasets = [xr.open_dataset(work / n) for n in names]
    return xr.merge(datasets, compat="override") if len(datasets) > 1 else datasets[0]


def raw_table(ds, stations: pd.DataFrame, day: dt.date) -> pd.DataFrame:
    idx = archive_grid.StationIndex(ds["latitude"].values, ds["longitude"].values,
                                    stations["latitude"].astype(float).values, stations["longitude"].astype(float).values)
    nbs = paper_neighbourhoods(ds["latitude"].values, ds["longitude"].values, stations)
    leads = lead_hours(ds["time"])
    parts = []
    for _, (nc_name, name) in VARIABLES.items():
        if nc_name not in ds:
            continue            # reported by `missing_cells`; never filled in
        da = ds[nc_name]
        arr = da.values.reshape(len(leads), -1, da.shape[-2], da.shape[-1])[:, 0]
        for i, lead in enumerate(leads):
            r40 = raw40_stats(arr[i], nbs)
            parts.append(pd.DataFrame({"cams_station_id": stations["station_key"].str.removeprefix("EEA:").values,
                                       "pollutant": name, "lead": int(lead), "raw_mean": r40[:, 0].astype("float32"),
                                       "raw_max": r40[:, 1].astype("float32"), "raw_std": r40[:, 2].astype("float32"),
                                       "_value": idx.bilinear(arr[i]).astype("float32")}))
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=[c for c in RAW40_COLUMNS if c != "issue_time"] + ["_value"])
    out = out[np.isfinite(out["_value"].astype(float))].drop(columns="_value")          # the archive's row filter
    out.insert(2, "issue_time", pd.Timestamp(day, tz="UTC"))
    if len(out) and sorted(out["lead"].unique()) != LEADS:
        raise ValueError(f"{day}: leads {sorted(out['lead'].unique())} != requested {LEADS}")
    return out.sort_values(["pollutant", "lead", "cams_station_id"], kind="mergesort").reset_index(drop=True)[RAW40_COLUMNS]


def missing_cells(table: pd.DataFrame) -> list[str]:
    """Pollutant/lead combinations G needs that have no RAW row at all ("pm25/40", ...)."""
    have = set(zip(table["pollutant"], table["lead"].astype(int)))
    return [f"{p}/{lead}" for p in POLLUTANTS for lead in LEADS if (p, lead) not in have]


def write_raw40(table: pd.DataFrame, path: Path) -> Path:
    t = table[RAW40_COLUMNS].assign(issue_time=pd.to_datetime(table["issue_time"], utc=True).dt.strftime("%Y-%m-%dT%H:%MZ"))
    return locking.write_csv_gz(t, path, float_format="%.9g")


def read_raw40(path) -> pd.DataFrame:
    """A locked raw40_<day>.csv.gz as written by `write_raw40`: values back to the float32 the archive stores."""
    return pd.read_csv(path, dtype={"cams_station_id": str, "pollutant": str, "lead": int,
                                    "raw_mean": "float32", "raw_max": "float32", "raw_std": "float32"})


def retrieve_grid(day: dt.date, zpath: Path) -> None:
    """The one ADS request (separate so that tests can replace it with a local grid file)."""
    import cdsapi

    client = cdsapi.Client(url=os.environ["ADS_API_URL"], key=os.environ["ADS_API_KEY"], quiet=True, timeout=900)
    client.retrieve(DATASET, build_request(day), str(zpath))


def capture(day: dt.date, out_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Request, extract, write raw40_<day>.csv.gz. Returns the table as read back from that file, and
    timing/size information (with the grid file's SHA-256 and the pollutant/lead cells without RAW)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    zpath = out_dir / f"raw_grid_{day}.zip"
    t0 = time.time()
    requested = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    retrieve_grid(day, zpath)
    t1 = time.time()
    grid = {"grid_file_sha256": hashlib.sha256(zpath.read_bytes()).hexdigest(), "grid_file_bytes": zpath.stat().st_size}
    ds = open_zip(zpath, out_dir / f"nc_{day}")
    table = raw_table(ds, load_stations(), day)
    ds.close()
    path = write_raw40(table, out_dir / f"raw40_{day}.csv.gz")
    zpath.unlink()
    table = read_raw40(path)
    info = {"requested_utc": requested, "request_seconds": round(t1 - t0, 1), "extract_seconds": round(time.time() - t1, 1),
            **grid, "rows": int(len(table)), "missing_cells": missing_cells(table), "file": path.name}
    return table, info
