"""Regulation table of the verified lakes and data files for the multi-lake dashboard.

Official danger thresholds (BAFU danger levels 2-5 = properties wl_1..wl_4 of the BAFU station list; level 3 = 'limite des hautes eaux'
in the fact sheets) come from data/Level0/bafu/hydro_sensor_pq.geojson. Capacity limits are transcribed from the 8 BAFU fact sheets
(data/Level0/bafu/regulation). Realistic maximum outflow comes from lake_operations.py.
Outputs: data/Level1/lake_regulation_table.csv, data/Level2/dashboard_lakes/{lakes_daily.json,lakes_meta.json}
"""
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from lake_operations import lev, out
from water_balance import net_inflow

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
feat = {f["properties"]["key"]: f["properties"] for f in json.load(open(ROOT / "data/Level0/bafu/hydro_sensor_pq.geojson"))["features"]}


def thr(key):
    p = feat.get(str(key), {})
    v = [p.get(f"wl_{i}") for i in range(1, 5)]
    return [float(re.match(r"[\d.]+", x).group()) if x else None for x in v]


# lake: (threshold level station, outflow station, area km2, downstream lake and lag days, sheet limit, note)
INFO = {
    "Léman": (2027, 2606, 582.2, None, None, "Seujet barrage (Geneva). No BAFU fact sheet."),
    "Bielersee": (2208, 2029, 39.3, None, 850, "Port barrage regulates Biel, Neuchâtel and Murten. Aare at Murgenthal must stay below 850 m3/s; forecast-based regulation since 2008."),
    "Thunersee": (2093, 2030, 48.1, "Bielersee:2", 100, "Flood tunnel up to 100 m3/s on top of the two sluices; Aare at Bern must not rise because of it. Before 2009 the outflow reached 300 m3/s only above 558.00 m."),
    "Brienzersee": (2023, 2457, 29.1, "Thunersee:0", 340, "Channel at Bödeli limited to 340 m3/s; outflow only increases if the lake level rises. Preventive lowering limited by the outlet sill."),
    "Vierwaldstättersee": (2207, 2152, 116.0, None, 430, "Reuss weir in Lucerne: up to 430 m3/s without damage since the 2008-2011 renovation; tolerance band 433.45-434.00 m."),
    "Zürichsee": (2209, 2099, 88.3, None, None, "Letten weir; regulation of 1977 with level and discharge for every day; preventive lowering allowed in emergencies; Sihl joins the Limmat below the weir."),
    "Lago di Lugano": (2021, 2167, 47.8, None, None, "Ponte Tresa barrage since 1963; regulation diagram by day of year; flood limit only 76 cm above mean level, level can rise 50-70 cm/day."),
}
lm = pd.read_csv(ROOT / "data/Level2/lake_outflow_realistic_max.csv").set_index("lake")
rows, meta, daily = [], [], []
for lake, (lst, ost, area, down, lim, note) in INFO.items():
    t = thr(lst); to = thr(ost)
    r = dict(lake=lake, level_station_for_thresholds=lst, danger2_m=t[0], danger3_m=t[1], danger4_m=t[2], danger5_m=t[3],
             outflow_station=ost, outflow_danger2_m3s=to[0], outflow_danger3_m3s=to[1], outflow_danger4_m3s=to[2], outflow_danger5_m3s=to[3],
             area_km2=area, q_mean_m3s=lm.loc[lake, "q_mean"], q_realistic_max_m3s=lm.loc[lake, "q_top10pct_levels_p99"], q_max_observed_m3s=lm.loc[lake, "q_max"],
             downstream=down, sheet_capacity_limit_m3s=lim, note=note)
    rows.append(r); meta.append(r)
    A = area * 1e6
    L, Q = lev[lake], out[lake]
    d = pd.concat([L.rename("level_m"), Q.rename("q_out")], axis=1)
    d["q_net"] = net_inflow(L, Q, A).rolling(3, center=True, min_periods=2).mean()
    d = d[d.index >= "1999-01-01"].dropna()
    for ts, x in d.iterrows():
        daily.append(dict(lake=lake, date=ts.strftime("%Y-%m-%d"), level_m=round(x.level_m, 3), q_out=round(x.q_out, 1), q_net=round(x.q_net, 1)))
tab = pd.DataFrame(rows); tab.to_csv(ROOT / "data/Level1/lake_regulation_table.csv", index=False)
od = ROOT / "data/Level2/dashboard_lakes"; od.mkdir(exist_ok=True)
json.dump({"rows": daily, "meta": {"period": "1999 to 2026", "q_net": "A dh/dt + Q_out, 3-day mean"}}, open(od / "lakes_daily.json", "w"), ensure_ascii=False, separators=(",", ":"))
json.dump({"rows": meta}, open(od / "lakes_meta.json", "w"), ensure_ascii=False)
print(tab.drop(columns="note").to_string(index=False)); print(len(daily), "daily rows", (od / "lakes_daily.json").stat().st_size // 1024, "KB")
