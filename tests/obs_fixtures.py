"""Deterministic fixtures: a few real sampling points of data/station_map.csv, hourly values with
gaps and long decimals, and benchmark slot tables.  Test inputs only; nothing here is data."""
import datetime as dt

import pandas as pd

from eaqf import capture_cams, capture_eea, contender, obs_freeze

SMAP = None


def stations(n_per_pollutant=3):
    global SMAP
    if SMAP is None:
        m = capture_eea.load_station_map()
        SMAP = pd.concat([m[m.pollutant == p].head(n_per_pollutant) for p in ("no2", "o3", "pm10", "pm25")],
                         ignore_index=True)
    return SMAP


def all_hours(issue_day, last_label, days_back=33):
    """Normalised and mapped hourly observations, every hour label from issue_day-days_back 00:00 to last_label."""
    start = dt.datetime.combine(issue_day - dt.timedelta(days=days_back), dt.time(0))
    times = pd.date_range(start, last_label, freq="h", tz="UTC")
    rows = []
    for i, r in enumerate(stations().itertuples()):
        for k, t in enumerate(times):
            if (k + i) % 11 == 0:
                continue                                    # gaps
            rows.append((r.station_id, r.country, r.pollutant, t, 5 + (i * 3.7 + k * 0.137) % 40 + 0.123456789,
                         1 + (k % 3 == 0), r.cams_station_id))
    return pd.DataFrame(rows, columns=["station_id", "country", "pollutant", "target_time", "obs", "n_records",
                                       "cams_station_id"])


def slot_table(issue_day):
    """CAMS slot rows (A 16 h, B 40 h, C 24 h, D 48 h after the 00 UTC issue), MOS and raw."""
    rows = []
    for i, r in enumerate(stations().itertuples()):
        for slot, lead in {v: k for k, v in capture_cams.SLOT_OF_LEAD.items()}.items():
            valid = dt.datetime.combine(issue_day, dt.time(0)) + dt.timedelta(hours=lead)
            for variant, shift in (("mos", 0.0), ("raw", 1.5)):
                rows.append((str(issue_day), r.cams_station_id, r.country, r.pollutant.upper(), variant, slot,
                             valid.strftime("%Y-%m-%dT%H:%MZ"), 8 + i + lead * 0.05 + shift))
    return pd.DataFrame(rows, columns=contender.SLOT_COLUMNS)


def frozen_format(frame):
    return obs_freeze.to_frozen_format(frame)
