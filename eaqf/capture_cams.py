"""Daily capture of CAMS forecasts at stations (benchmark and reference).

Source: Atmosphere Data Store dataset
"cams-europe-air-quality-forecasts-optimised-at-observation-sites"
(doi:10.24381/2cce4067), which serves, per station, both the MOS-optimised
forecast (the benchmark, CAMS-MOS) and the raw ensemble interpolated to the
station (type "raw").

The request and the file layout follow what Nir's research code used to build
the paper's data set (aqf/01_gather_data/03_cams_MOS): a zip of semicolon-
separated files named  <variant>_D<day>_<SPECIES>_hourly_<run date>_<CC>.csv
with columns station_id, datetime, lead_time_hour, species and
conc_mos_micrograms_per_m3 or conc_raw_micrograms_per_m3.

Credentials are read from the environment (ADS_API_URL, ADS_API_KEY) and are
never written anywhere.  Nothing in this module publishes data.

NOT YET RUN AGAINST THE LIVE SERVICE (15 Nov 2026).  The parser is tested on
synthetic files in the documented layout; the first real retrieval is the
"smoke-capture" workflow.
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
import re
import zipfile
from pathlib import Path

import pandas as pd

from . import locking

DATASET = "cams-europe-air-quality-forecasts-optimised-at-observation-sites"
VARIABLES = ["nitrogen_dioxide", "ozone", "particulate_matter_10um", "particulate_matter_2.5um"]
COUNTRIES = [
    "austria", "belgium", "bosnia_and_herzegovina", "bulgaria", "croatia", "cyprus", "czechia",
    "denmark", "estonia", "finland", "france", "germany", "greece", "hungary", "iceland",
    "ireland", "italy", "latvia", "lithuania", "luxembourg", "netherlands", "north_macedonia",
    "norway", "poland", "portugal", "romania", "serbia", "slovakia", "slovenia", "spain",
    "sweden", "switzerland", "united_kingdom",
]
LEAD_TIMES = ["0-23", "24-47", "48-71", "72-95"]
TYPES = ["raw", "mos_optimised"]

# Lead time in hours from the 00 UTC issue -> slot letter of the protocol.
SLOT_OF_LEAD = {16: "A", 40: "B", 24: "C", 48: "D"}

FILE_PATTERN = re.compile(
    r"^(?P<variant>mos|raw)_D(?P<day>\d)_(?P<species>[A-Z0-9.]+)_hourly_"
    r"(?P<run_date>\d{4}-\d{2}-\d{2})_(?P<country>[A-Z]{2})\.csv$"
)
VALUE_COLUMN = {"mos": "conc_mos_micrograms_per_m3", "raw": "conc_raw_micrograms_per_m3"}
COLUMNS = ["run_date", "station_id", "country", "pollutant", "variant",
           "lead_time_hour", "valid_time_utc", "slot", "value_ugm3"]


def build_request(run_date: dt.date, countries=None) -> dict:
    return {
        "variable": VARIABLES,
        "country": list(countries) if countries else COUNTRIES,
        "type": TYPES,
        "leadtime_hour": LEAD_TIMES,
        "include_station_metadata": "yes",
        "year": [f"{run_date:%Y}"],
        "month": [f"{run_date:%m}"],
        "day": [f"{run_date:%d}"],
    }


def retrieve(run_date: dt.date, target: Path, countries=None) -> Path:
    """Download the zip for one run date.  Needs ADS_API_URL and ADS_API_KEY."""
    import cdsapi  # imported here so that parsing and tests do not need it

    client = cdsapi.Client(url=os.environ["ADS_API_URL"], key=os.environ["ADS_API_KEY"],
                           quiet=True, progress=False)
    target.parent.mkdir(parents=True, exist_ok=True)
    client.retrieve(DATASET, build_request(run_date, countries), str(target))
    return target


def parse_zip(path) -> pd.DataFrame:
    """Read every forecast file in the archive into one tidy table."""
    frames = []
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            m = FILE_PATTERN.match(Path(name).name)
            if not m:
                continue                      # station lists and anything else
            col = VALUE_COLUMN[m["variant"]]
            df = pd.read_csv(io.BytesIO(z.read(name)), sep=";", dtype={"station_id": str})
            missing = {"station_id", "datetime", "lead_time_hour", col} - set(df.columns)
            if missing:
                raise ValueError(f"{name}: missing columns {sorted(missing)}")
            lead = pd.to_numeric(df["lead_time_hour"], errors="coerce").astype("Int64")
            frames.append(pd.DataFrame({
                "run_date": m["run_date"],
                "station_id": df["station_id"],
                "country": m["country"],
                "pollutant": m["species"],
                "variant": m["variant"],
                "lead_time_hour": lead,
                "valid_time_utc": pd.to_datetime(df["datetime"], utc=True, errors="coerce")
                                    .dt.strftime("%Y-%m-%dT%H:%MZ"),
                "slot": lead.map(SLOT_OF_LEAD).astype("object"),
                "value_ugm3": pd.to_numeric(df[col], errors="coerce"),
            }))
    if not frames:
        raise ValueError("no forecast files found in archive")
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["pollutant", "variant", "station_id", "lead_time_hour"],
                           kind="mergesort").reset_index(drop=True)[COLUMNS]


def write_canonical(df: pd.DataFrame, path: Path) -> Path:
    """Write the table in a fixed text form, so that its hash is reproducible."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gz":                      # reproducible gzip, hashed as stored
        return locking.write_csv_gz(df, path, float_format="%.4f", na_rep="")
    df.to_csv(path, index=False, float_format="%.4f", lineterminator="\n", na_rep="")
    return path


def summarise(df: pd.DataFrame) -> dict:
    scored = df[df["slot"].notna()]
    return {
        "rows": int(len(df)),
        "stations": int(df["station_id"].nunique()),
        "countries": int(df["country"].nunique()),
        "pollutants": sorted(df["pollutant"].unique().tolist()),
        "variants": sorted(df["variant"].unique().tolist()),
        "lead_time_hour_min": int(df["lead_time_hour"].min()),
        "lead_time_hour_max": int(df["lead_time_hour"].max()),
        "missing_values": int(df["value_ugm3"].isna().sum()),
        "rows_in_scored_slots": int(len(scored)),
        "slots_present": sorted(scored["slot"].unique().tolist()),
        "stations_per_pollutant_mos_slot_A": {
            p: int(g["station_id"].nunique())
            for p, g in scored[(scored.variant == "mos") & (scored.slot == "A")].groupby("pollutant")
        },
    }


def capture(run_date: dt.date, out_dir: Path, countries=None, archive: Path | None = None,
            gzip_table: bool = False) -> dict:
    """Retrieve (or reuse `archive`), parse, write the canonical file and a manifest.
    With gzip_table the table is written as cams_<day>.csv.gz (the daily lock)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = archive or retrieve(run_date, out_dir / f"cams_{run_date}.zip", countries)
    df = parse_zip(zip_path)
    table = write_canonical(df, out_dir / (f"cams_{run_date}.csv.gz" if gzip_table else f"cams_{run_date}.csv"))
    manifest = locking.build_manifest(str(run_date), {"cams_archive": zip_path, "cams_table": table})
    (out_dir / f"manifest_{run_date}.json").write_bytes(locking.manifest_bytes(manifest))
    return {"manifest": manifest, "summary": summarise(df)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Capture one day of CAMS station forecasts.")
    ap.add_argument("--date", help="run date YYYY-MM-DD (default: today, UTC)")
    ap.add_argument("--out", default="capture_out")
    ap.add_argument("--countries", help="comma-separated subset, for tests")
    a = ap.parse_args(argv)
    run_date = dt.date.fromisoformat(a.date) if a.date else dt.datetime.now(dt.timezone.utc).date()
    countries = [c.strip() for c in a.countries.split(",")] if a.countries else None
    started = dt.datetime.now(dt.timezone.utc)
    result = capture(run_date, Path(a.out), countries)
    result["started_utc"] = started.isoformat(timespec="seconds")
    result["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
