"""Storage needs on rivers at the gauged stations: flood volume above the BAFU alert thresholds and drought deficit below the reference low flow.

Q347 reference = mean over the years of the 5th percentile of the daily discharge of the year (flow exceeded 347 days a year; basis of the Swiss residual-flow rules).
FLOOD per station and year: volume above each of the four BAFU discharge alert thresholds (properties wl_1..wl_4 of the BAFU station list): V_k = sum (Q - thr_k)+ dt,
          also the number of days above and the peak.  A volume above a threshold is what a retention basin or an upstream reservoir would have to hold to keep the river below it.
DROUGHT per station and year (May-October): deficit = sum (Q347_ref - Q)+ dt = water to add (stored upstream or released) to hold the river at its reference low flow;
          days below the reference, minimum 7-day flow.
Stations downstream of strong hydropower or lakes are included but flagged with the CAMELS-CH regulation attributes.
Output: data/Level2/river_storage_by_station_year.csv, figures/river_storage.png
Run from the project root: python src/river_storage.py
"""
import json
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from water_balance import read_station

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
props = {f["properties"]["key"]: f["properties"] for f in json.load(open(ROOT / "data/Level0/bafu/hydro_sensor_pq.geojson"))["features"]}
dom = pd.read_csv(ROOT / "data/Level1/station_domain.csv", dtype={"station": str}).set_index("station")


def thr(no):
    p = props.get(str(no), {})
    out = []
    for i in range(1, 5):
        v = p.get(f"wl_{i}") or ""
        out.append(float(re.match(r"[\d.]+", v).group()) if re.match(r"[\d.]+", v) and "m³/s" in v else np.nan)
    return out


rows = []
for no in dom.index:
    try:
        q = read_station(no, "Q").loc["1999":"2025"]
    except FileNotFoundError:
        continue
    q = q[q > -1]
    if q.notna().sum() < 5 * 365:
        continue
    ann = q.groupby(q.index.year)
    ok_years = [y for y, g in ann if g.notna().sum() > 330]
    if len(ok_years) < 5:
        continue
    q347 = pd.Series({y: ann.get_group(y).quantile(0.05) for y in ok_years}).mean()
    t = thr(no)
    for y in ok_years:
        g = q[q.index.year == y]
        w = g.loc[f"{y}-05-01":f"{y}-10-31"]
        r = dict(station=no, label=dom.loc[no, "label"], year=y, area_km2=dom.loc[no, "area_km2"], Q347_ref=q347, peak=g.max(), min7=g.rolling(7, min_periods=5).mean().min(),
                 drought_deficit_Mm3=((q347 - w).clip(lower=0) * 86400).sum() / 1e6, days_below_Q347=int((w < q347).sum()))
        for k, th in enumerate(t, start=2):
            r[f"thr{k}_m3s"] = th
            r[f"flood_vol_above_thr{k}_Mm3"] = ((g - th).clip(lower=0) * 86400).sum() / 1e6 if not np.isnan(th) else np.nan
            r[f"days_above_thr{k}"] = int((g > th).sum()) if not np.isnan(th) else np.nan
        rows.append(r)
R = pd.DataFrame(rows)
R = R.merge(dom[["glac_frac", "hp_qturb", "karst_perc"]], left_on="station", right_index=True, how="left")
R.round(3).to_csv(ROOT / "data/Level2/river_storage_by_station_year.csv", index=False)
print(R.station.nunique(), "stations;", R.year.nunique(), "years")
d = R.groupby("year").agg(deficit_Mm3=("drought_deficit_Mm3", "sum"), stations_below_ref=("days_below_Q347", lambda x: (x > 30).sum()))
print("Drought: summed deficit over the stations and number of stations with more than 30 days below Q347 (May-October):")
print(d.round(0).sort_values("deficit_Mm3", ascending=False).head(8).to_string())
f = R.groupby("year").agg(vol3=("flood_vol_above_thr3_Mm3", "sum"), n=("days_above_thr3", lambda x: (x > 0).sum()))
print("Flood: volume above alert threshold 3 summed over stations, and stations exceeding it:")
print(f.round(0).sort_values("vol3", ascending=False).head(8).to_string())
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4))
ax[0].bar(d.index, d.deficit_Mm3, color="C1"); ax[0].set_title("Drought: deficit below Q347, summed over gauged stations (Mm³, May-Oct)")
ax[1].bar(f.index, f.vol3, color="C0"); ax[1].set_title("Flood: volume above alert threshold 3 (Mm³, stations summed)")
fig.tight_layout(); fig.savefig(ROOT / "figures/river_storage.png", dpi=130)
