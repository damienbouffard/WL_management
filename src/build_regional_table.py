"""Training table for the regional discharge model: daily station discharge, catchment-mean rain, static descriptors.

Output: data/Level2/regional_table.csv      long format (station, date, Q m3/s, P mm/day), 1999-2025, link_quality 'good' only
        data/Level2/regional_stations.csv   static descriptors + runoff ratio (diagnostic of the station-catchment link)
Runoff ratio = mean specific discharge / mean rain. Values far from 0.3-1.1 point to diversions, glaciers or a wrong link.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
st = pd.read_csv(ROOT / "data/Level1/catchments/station_catchments.csv", dtype={"station": str})
rain = pd.read_csv(ROOT / "data/Level2/catchment_rain_daily.csv", index_col=0, parse_dates=True)
rain.columns = rain.columns.astype(str)

from water_balance import read_station

recs, ratio = [], {}
for _, r in st.iterrows():
    try:
        q = read_station(r["station"], "Q")
    except FileNotFoundError:
        continue
    q = q.loc["1999-01-01":"2025-12-31"]
    p = rain[r["station"]].reindex(q.index)
    ok = q.notna() & p.notna()
    if ok.sum() < 365:
        continue
    spec_mm = q[ok].mean() * 86400 * 365.25 / (r["area_km2"] * 1e6) * 1000
    ratio[r["station"]] = (spec_mm / (p[ok].mean() * 365.25), int(ok.sum()), q[ok].mean())
    if r["link_quality"] == "good":
        recs.append(pd.DataFrame({"station": r["station"], "date": q.index[ok], "Q": q[ok].to_numpy(), "P": p[ok].to_numpy()}))

tab = pd.concat(recs)
tab.to_csv(ROOT / "data/Level2/regional_table.csv", index=False, float_format="%.3f")
rs = pd.DataFrame(ratio, index=["runoff_ratio", "n_days", "Q_mean"]).T.rename_axis("station").reset_index()
st = st.merge(rs, on="station", how="left")
st.to_csv(ROOT / "data/Level2/regional_stations.csv", index=False, float_format="%.3f")
g = st[(st.link_quality == "good") & st.runoff_ratio.notna()]
print(len(tab), "rows;", tab.station.nunique(), "stations with 'good' link and >= 1 year of data")
print("runoff ratio quantiles (good links):", g.runoff_ratio.quantile([.05, .25, .5, .75, .95]).round(2).to_dict())
print("outside 0.3-1.2:", g[(g.runoff_ratio < 0.3) | (g.runoff_ratio > 1.2)][["station", "label", "area_km2", "runoff_ratio"]].round(2).to_string())
print(st[st.station.isin(["2486", "2203", "2432", "2433", "2493"])][["station", "label", "area_km2", "runoff_ratio", "Q_mean"]].round(2).to_string())
