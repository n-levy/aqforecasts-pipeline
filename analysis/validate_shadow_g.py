"""Equivalence of the shadow G (eaqf.shadow_g) with the paper's registered G, October 2026.

Inputs rebuilt from the paper's registered 2026 cell tables (OSF 2ehj9, `tables_2026/<slug>_slot<X>.parquet`, rows
cleaned as the paper's loader does): per issue day, a CAMS slot table (variant "mos"), observations per sampling
point, the station map (sampling point -> EoI code) and RAW per EoI code, issue time and lead. For every issue day
D = 1 ... 31 Oct 2026, eaqf.shadow_g.history_rows + forecast run exactly as in production (history = slot tables of
D-32 ... D-1, observations before D), and G is compared with the registered G of the same station-hours
(`results_exploratory/rows/2026_<slug>_<X>.parquet`, equal to the registered predictions).
Usage: python analysis/validate_shadow_g.py <tables_2026_dir> <rows_dir> <output_dir>
"""
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eaqf import contender, shadow_g  # noqa: E402

tab, rows_dir, out = map(Path, sys.argv[1:4])
SLUG = {"NO2": "no2", "O3": "o3", "PM10": "pm10", "PM25": "pm25"}
LEADS = {"A": 16, "B": 40, "C": 24, "D": 48}
first, last = dt.date(2026, 10, 1), dt.date(2026, 10, 31)


def cleaned(poll, slot):
    s, lead = SLUG[poll], LEADS[slot]
    d = pd.read_parquet(tab / f"{s}_slot{slot}.parquet")
    d = d.rename(columns={f"target_{s}": "obs", f"cams_raw_{s}_40km_mean": "raw_mean", f"cams_raw_{s}_40km_max": "raw_max",
                          f"cams_raw_{s}_40km_std": "raw_std", f"cams_mos_{s}_l{lead}": "mos"})
    req = ["station_id", "raw_mean", "mos", "obs", "target_time"] + ([] if slot == "D" else ["raw_max", "raw_std"])
    d = d.dropna(subset=req)
    d["target_time"] = pd.to_datetime(d.target_time, utc=True)
    d = d[(d.target_time >= pd.Timestamp("2026-08-15", tz="UTC")) & (d.target_time < pd.Timestamp("2026-11-03", tz="UTC"))]
    return d.assign(slot=slot, lead=lead, issue_time=d.target_time - pd.Timedelta(hours=lead))


res = []
for poll, s in SLUG.items():
    d = pd.concat([cleaned(poll, sl) for sl in LEADS], ignore_index=True)
    smap = d[["station_id", "station_eoi_code"]].drop_duplicates().rename(columns={"station_eoi_code": "cams_station_id"}).assign(pollutant=s)
    assert not smap.duplicated(["station_id"]).any()
    slots_all = d[["station_eoi_code", "slot", "target_time", "issue_time", "mos"]].drop_duplicates()
    assert not slots_all.duplicated(["station_eoi_code", "slot", "target_time"]).any()
    slots_all = pd.DataFrame({"run_date": slots_all.issue_time.dt.strftime("%Y-%m-%d"), "station_id": slots_all.station_eoi_code,
                              "country": slots_all.station_eoi_code.str[:2], "pollutant": poll, "variant": "mos",
                              "slot": slots_all.slot, "valid_time_utc": slots_all.target_time.dt.strftime("%Y-%m-%dT%H:%MZ"),
                              "value_ugm3": slots_all.mos})
    by_day = dict(tuple(slots_all.groupby("run_date")))
    obs = d[["station_id", "target_time", "obs"]].drop_duplicates(["station_id", "target_time"]).assign(pollutant=s)
    raw = d[["station_eoi_code", "issue_time", "lead", "raw_mean"]].drop_duplicates().rename(columns={"station_eoi_code": "cams_station_id"})
    raw = shadow_g.raw_table(raw.assign(pollutant=s))
    reg = {sl: pd.read_parquet(rows_dir / f"2026_{s}_{sl}.parquet", columns=["station_id", "target_time", "G"]) for sl in LEADS}
    for sl in reg:
        reg[sl]["target_time"] = pd.to_datetime(reg[sl].target_time, utc=True)
    day = first
    while day <= last:
        past = [by_day.get(str(x)) for x in contender.history_days(day)]
        o = obs[obs.target_time < pd.Timestamp(day, tz="UTC")]
        hist = shadow_g.history_rows(past, o, smap, raw)
        fc = shadow_g.forecast(day, by_day[str(day)], hist, raw, smap)
        fc["target_time"] = pd.to_datetime(fc.target_time_utc, utc=True)
        for sl, f in fc.groupby("slot"):
            m = f.merge(reg[sl], on=["station_id", "target_time"], how="inner")
            if len(m) == 0:
                continue
            diff = np.abs(m.g_ugm3 - m.G)
            res.append({"pollutant": poll, "slot": sl, "issue_date": str(day), "compared": len(m), "registered_rows": None,
                        "shadow_without_value": int(m.g_ugm3.isna().sum()), "max_abs_diff": float(diff.max()),
                        "mismatches_gt_1e-6": int((diff > 1e-6).sum()), "fallback": int(f.fallback.sum())})
        day += dt.timedelta(days=1)
    print(poll, "done", flush=True)

t = pd.DataFrame(res).drop(columns="registered_rows")
t.to_csv(out / "validate_shadow_g.csv", index=False)
c = t.groupby(["pollutant", "slot"]).agg(compared=("compared", "sum"), max_abs_diff=("max_abs_diff", "max"),
                                          mismatches=("mismatches_gt_1e-6", "sum"), without_value=("shadow_without_value", "sum"),
                                          fallback=("fallback", "sum")).reset_index()
pd.set_option("display.width", 200); print(c.to_string(index=False))
print("TOTAL compared:", int(c.compared.sum()), " worst max_abs_diff:", c.max_abs_diff.max(), " mismatches > 1e-6:", int(c.mismatches.sum()))
