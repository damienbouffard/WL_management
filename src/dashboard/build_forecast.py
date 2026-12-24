"""Dashboard dataset wl_forecast: the latest 5-day forecast of the stations (control, 10-90 % of the members, maximum, peak-corrected maximum, alert levels)
and of the lakes (level, 10-50-90 %, maximum). Run after src/run_daily.py: python src/dashboard/build_forecast.py [RUN]  ->  data/Level2/dashboard_v2/forecast.json"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LAKE_ID = {"Lucerne": "L_Vierwaldstättersee", "Geneva": "L_Léman"}
run = sys.argv[1] if len(sys.argv) > 1 else sorted(p.stem[-10:] for p in (ROOT / "data/Level2/forecast").glob("forecast_2*.csv"))[-1]
HAZ = pd.read_csv(ROOT / "data/Level1/regulation/lake_hazard_levels_2026-12-24.csv").set_index("lake")
f = pd.read_csv(ROOT / f"data/Level2/forecast/forecast_{run}.csv", dtype={"station": str}); lk = pd.read_csv(ROOT / f"data/Level2/forecast/lakes_{run}.csv")
sites = {r["id"] for r in json.load(open(ROOT / "data/Level2/dashboard_v2/sites.json"))["rows"]}
rows = []
for s, g in f.groupby("station"):
    if s not in sites:
        continue
    g = g.sort_values("date"); r = dict(id=s, run=run, d0=g.date.iloc[0], n=len(g), last_obs_days=int(g.days_since_last_obs.iloc[0]))
    for k, c in (("ctrl", "q_ctrl"), ("p10", "q10"), ("p50", "q50"), ("p90", "q90"), ("max", "q_max"), ("pmax", "qp_max")):
        r[k] = [round(float(v), 2) for v in g[c]]
    r["warn"] = [int(v) for v in g.warning_ctrl.fillna(0)]; r["watch"] = [int(v) for v in g.watch_max.fillna(0)]; rows.append(r)
for name, g in lk.groupby("lake"):
    sid = LAKE_ID.get(name, "L_" + name.replace(" ", ""))
    if sid not in sites:
        continue
    p = {sc: x.sort_values("date") for sc, x in g.groupby("scenario")}
    r = dict(id=sid, run=run, d0=p["p50"].date.iloc[0], n=len(p["p50"]), last_level=float(p["p50"].last_level_m.iloc[0]), last_obs=p["p50"].last_observed.iloc[0],
             **{k: [round(float(v), 3) for v in p[sc].level_m] for k, sc in (("ctrl", "ctrl"), ("p10", "p10"), ("p50", "p50"), ("p90", "p90"), ("max", "max"))})
    if name in HAZ.index:   # BAFU hazard stage (1-5) of the level, thresholds read from the fact sheets (data/Level1/regulation/lake_hazard_levels_2026-12-24.csv)
        t = HAZ.loc[name, ["stage2_from_m", "stage3_from_m", "stage4_from_m", "stage5_from_m"]].to_numpy(float)
        r["hz_thr"] = [float(x) for x in t]; r["hz_ctrl"] = [int(1 + (v >= t).sum()) for v in r["ctrl"]]; r["hz_max"] = [int(1 + (v >= t).sum()) for v in r["max"]]
    rows.append(r)
out = dict(rows=rows, meta=dict(run=run, issued=f"{run[:4]}-{run[4:6]}-{run[6:8]} {run[8:]}:00 UTC"))
p = ROOT / "data/Level2/dashboard_v2/forecast.json"; json.dump(out, open(p, "w"), separators=(",", ":"), ensure_ascii=False); print(run, len(rows), "sites,", p.stat().st_size // 1024, "KB")
