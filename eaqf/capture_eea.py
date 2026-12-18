"""Capture of EEA up-to-date station observations (ground truth).

Source: the EEA air quality download service, dataset 1 (up-to-date,
unverified "E2a" data).  A request returns a list of parquet file URLs, one
per sampling point; each file has the columns Samplingpoint, Pollutant,
Start, End, Value, Unit, AggType, Validity, Verification.

Conventions, all taken from the founding paper's processing:

* the unit of observation is the sampling point; the identifier is the
  EEA sampling point with its country prefix removed ("LU/SPO-..." ->
  "SPO-...");
* an hourly value is assigned to the END of its averaging hour, in UTC;
* a sampling point is linked to the CAMS station through the station EoI
  code, using the frozen table data/station_map.csv.  Sampling points that
  are not in the table are not scored.

Quality rules.  The paper used a longer screening that included a
data-dependent percentile cut and temporal checks.  A live service needs
rules that are fixed in advance and need no later data, so only fixed rules
are applied here (see QA_RULES).  They are [proposed] in the protocol draft.

Not yet run against the live service from this repository: the sandbox this
was written in cannot reach the EEA host.  The smoke-test workflow runs it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

API_URLS = "https://eeadmz1-downloads-api-appservice.azurewebsites.net/ParquetFile/urls"
DATASET_UP_TO_DATE = 1
POLLUTANT_CODES = {8: "no2", 7: "o3", 5: "pm10", 6001: "pm25"}
POLLUTANT_NAMES = ["NO2", "O3", "PM10", "PM2.5"]
COUNTRY_CODES = [
    "AD", "AL", "AT", "BA", "BE", "BG", "CH", "CY", "CZ", "DE", "DK", "EE",
    "ES", "FI", "FR", "GB", "GR", "HR", "HU", "IE", "IS", "IT", "LT", "LU",
    "LV", "ME", "MK", "MT", "NL", "NO", "PL", "PT", "RO", "RS", "SE", "SI",
    "SK", "TR", "XK",
]

SENTINELS = (-9900.0, -999.0, -100.0, -99.0)
MIN_VALUE = -2.0
HARD_MAX = {"no2": 1000.0, "o3": 500.0, "pm10": 1000.0, "pm25": 500.0}
SPAN_TOLERANCE_HOURS = 0.1
QA_RULES = (
    "validity flag must be positive",
    "unit must be ug.m-3",
    "averaging period must be one hour",
    "value must not be a missing-data sentinel",
    f"value must be at least {MIN_VALUE}",
    "value must not exceed the pollutant's hard maximum",
)
COLUMNS = ["station_id", "country", "pollutant", "target_time", "obs", "n_records"]
STATION_MAP = Path(__file__).resolve().parent.parent / "data" / "station_map.csv"


def strip_country_prefix(sampling_point: str) -> str:
    return sampling_point.split("/", 1)[1] if "/" in sampling_point else sampling_point


def build_request(countries, start: dt.datetime, end: dt.datetime, dataset: int = DATASET_UP_TO_DATE) -> dict:
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    return {
        "countries": list(countries),
        "cities": [],
        "pollutants": POLLUTANT_NAMES,
        "dataset": dataset,
        "dateTimeStart": start.strftime(fmt),
        "dateTimeEnd": end.strftime(fmt),
        "aggregationType": "hour",
    }


def parse_url_list(text: str) -> list[str]:
    """The service answers with a header line followed by one URL per line."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return [ln for ln in lines[1:] if ln.lower().startswith("http")]


def _utc(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def normalise(raw: pd.DataFrame, start=None, end=None) -> pd.DataFrame:
    """Apply the fixed quality rules and return one row per sampling point and hour."""
    if raw.empty:
        return pd.DataFrame(columns=COLUMNS)
    df = raw.copy()
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce").astype(float)
    df["Start"] = pd.to_datetime(df["Start"], utc=True, errors="coerce")
    df["End"] = pd.to_datetime(df["End"], utc=True, errors="coerce")
    df["pollutant"] = pd.to_numeric(df["Pollutant"], errors="coerce").map(POLLUTANT_CODES)
    span = (df["End"] - df["Start"]) / pd.Timedelta(hours=1)
    ok = df["pollutant"].notna() & df["Value"].notna() & df["End"].notna()
    ok &= pd.to_numeric(df["Validity"], errors="coerce") > 0
    ok &= df["Unit"] == "ug.m-3"
    ok &= (span - 1.0).abs() <= SPAN_TOLERANCE_HOURS
    if "AggType" in df.columns:
        ok &= df["AggType"] == "hour"
    ok &= ~df["Value"].isin(SENTINELS)
    ok &= df["Value"] >= MIN_VALUE
    ok &= df["Value"] <= df["pollutant"].map(HARD_MAX).fillna(np.inf)
    if start is not None:
        ok &= df["End"] >= _utc(start)
    if end is not None:
        ok &= df["End"] <= _utc(end)
    df = df[ok]
    sp = df["Samplingpoint"].astype(str)
    df = df.assign(
        station_id=sp.map(strip_country_prefix),
        country=sp.str.split("/", n=1).str[0].where(sp.str.contains("/"), ""),
        target_time=df["End"],
    )
    out = (
        df.groupby(["station_id", "country", "pollutant", "target_time"], as_index=False)
        .agg(obs=("Value", "mean"), n_records=("Value", "size"))
        .sort_values(["pollutant", "station_id", "target_time"])
        .reset_index(drop=True)
    )
    return out[COLUMNS]


def load_station_map(path: Path = STATION_MAP) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str)


def attach_cams_station(obs: pd.DataFrame, station_map: pd.DataFrame) -> pd.DataFrame:
    """Add the CAMS station identifier (EoI code); unmapped sampling points are dropped."""
    m = station_map[["station_id", "pollutant", "cams_station_id"]].drop_duplicates(["station_id", "pollutant"])
    return obs.merge(m, on=["station_id", "pollutant"], how="inner")


def prefilter(raw: pd.DataFrame, start=None, end=None, hours=None) -> pd.DataFrame:
    """Cut one downloaded file to the window (and, optionally, to given UTC hours of
    the end time) before it is kept in memory.  The service returns whole files."""
    if raw.empty or "End" not in raw.columns:
        return raw.iloc[0:0]
    end_time = pd.to_datetime(raw["End"], utc=True, errors="coerce")
    keep = end_time.notna()
    if start is not None:
        keep &= end_time >= _utc(start)
    if end is not None:
        keep &= end_time <= _utc(end)
    if hours is not None:
        keep &= end_time.dt.hour.isin(list(hours)) & (end_time.dt.minute == 0)
    return raw[keep]


def retrieve(countries, start: dt.datetime, end: dt.datetime, session=None, hours=None,
             workers: int = 8, transform=None) -> tuple[pd.DataFrame, dict]:
    """Download raw records for the window.  Returns the raw table and a fetch log.
    `transform`, if given, is applied to each file's records before they are kept
    (it keeps memory small when a long window is read with all hours)."""
    from concurrent.futures import ThreadPoolExecutor

    import requests

    s = session or requests.Session()
    frames, log = [], {"countries": {}, "errors": []}

    def fetch(url):
        r = s.get(url, timeout=600)
        r.raise_for_status()
        frame = prefilter(pd.read_parquet(io.BytesIO(r.content)), start, end, hours)
        return transform(frame) if transform is not None and len(frame) else frame

    def attempt(url):
        for i in range(3):
            try:
                return fetch(url), None
            except Exception as exc:  # one bad file must not lose the day
                err = exc
        return None, err

    for cc in countries:
        try:
            resp = s.post(API_URLS, json=build_request([cc], start, end), timeout=600)
            resp.raise_for_status()
            urls = parse_url_list(resp.text)
        except Exception as exc:
            log["errors"].append(f"{cc} url list: {exc}")
            log["countries"][cc] = {"urls": 0, "files": 0}
            continue
        n = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for url, (frame, err) in zip(urls, pool.map(attempt, urls)):
                if err is not None:
                    log["errors"].append(f"{cc} {url.rsplit('/', 1)[-1]}: {err}")
                else:
                    n += 1
                    if len(frame):
                        frames.append(frame)
        log["countries"][cc] = {"urls": len(urls), "files": n}
    raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return raw, log


def summarise(obs: pd.DataFrame, mapped: pd.DataFrame, now: dt.datetime | None = None) -> dict:
    now = pd.Timestamp(now or dt.datetime.now(dt.timezone.utc))
    out = {"rows": int(len(obs)), "rows_mapped": int(len(mapped)), "by_pollutant": {}}
    for p, g in obs.groupby("pollutant"):
        latest = g.groupby("station_id")["target_time"].max()
        delay = (now - latest) / pd.Timedelta(hours=1)
        out["by_pollutant"][p] = {
            "sampling_points": int(g["station_id"].nunique()),
            "sampling_points_mapped": int(mapped.loc[mapped["pollutant"] == p, "station_id"].nunique()),
            "latest_hour": str(g["target_time"].max()),
            "median_delay_hours": round(float(delay.median()), 1),
            "p90_delay_hours": round(float(delay.quantile(0.9)), 1),
        }
    return out


def capture(start: dt.datetime, end: dt.datetime, out_dir: Path, countries=None, hours=None) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw, log = retrieve(countries or COUNTRY_CODES, start, end, hours=hours)
    obs = normalise(raw, start, end)
    mapped = attach_cams_station(obs, load_station_map())
    tag = f"{start:%Y%m%dT%H}_{end:%Y%m%dT%H}"
    path = out_dir / f"eea_obs_{tag}.csv"
    mapped.to_csv(path, index=False, lineterminator="\n")
    summary = summarise(obs, mapped)
    summary["file"] = str(path)
    summary.update({"start": str(start), "end": str(end), "raw_rows": int(len(raw)), "fetch": log})
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--end", default="", help="last hour, YYYY-MM-DDTHH (UTC); default now")
    ap.add_argument("--hours", type=int, default=72, help="length of the window")
    ap.add_argument("--out", required=True)
    ap.add_argument("--countries", default="", help="comma-separated ISO codes; default all")
    a = ap.parse_args(argv)
    end = (dt.datetime.strptime(a.end, "%Y-%m-%dT%H") if a.end else dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)).replace(
        minute=0, second=0, microsecond=0)
    start = end - dt.timedelta(hours=a.hours)
    cc = [c.strip().upper() for c in a.countries.split(",") if c.strip()] or None
    print(json.dumps(capture(start, end, Path(a.out), cc), indent=2))


if __name__ == "__main__":
    main()
