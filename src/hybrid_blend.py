"""Blend of the hybrid model and the LightGBM model at the gauges left out of training (hydropower basins are the weak point of both).
For each gauge the weight w of the hybrid (0 to 1, steps of 0.1) is chosen on 1999-2023 by the sum of NSE and NSE of the logarithm; the blend w*hybrid + (1-w)*LightGBM is scored on 2024-2026.
A common weight (median of the gauge weights) is also scored. Hydropower share (hp, percent of the natural flow) is taken from the dashboard site list.
Run: python src/hybrid_blend.py [tag]   Output: data/Level2/hybrid/blend{tag}.csv"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
H = ROOT / "data/Level2/hybrid"; TAG = sys.argv[1] if len(sys.argv) > 1 else "_gd_hr_lq_go"
FILES = {"Aare": "discharge_aare{t}.csv", "Reuss": "reuss{t}_discharge.csv", "Rhone": "rhone{t}_discharge.csv", "Limmat": "limmat{t}_discharge.csv", "Alpine Rhine": "rhine{t}_discharge.csv", "Ticino": "ticino{t}_discharge.csv"}
cv = pd.read_csv(ROOT / "data/Level2/q_v5/cv_predictions.csv", dtype={"station": str}, parse_dates=["date"]); obs = cv.pivot(index="date", columns="station", values="Q")
sites = {r["id"]: r for r in json.load(open(ROOT / "data/Level2/dashboard_v2/sites.json"))["rows"]}


def nse(o, m):
    return 1 - np.sum((o - m) ** 2) / np.sum((o - o.mean()) ** 2)


def sc(o, m):
    return nse(o, m), nse(np.log(o + 0.05 * o.mean()), np.log(np.maximum(m, 0) + 0.05 * o.mean()))


rows = []
for sysname, f in FILES.items():
    p = H / f.format(t=TAG)
    if not p.exists():
        continue
    d = pd.read_csv(p, index_col=0, parse_dates=True)
    for c in [c for c in d.columns if not c.endswith("_lgb")]:
        if c + "_lgb" not in d.columns or c not in obs.columns:
            continue
        x = pd.concat([obs[c].rename("o"), d[c].rename("h"), d[c + "_lgb"].rename("g")], axis=1).dropna()
        a, b = x[:"2023-12-31"], x["2024-01-01":]
        if len(a) < 1000 or len(b) < 300:
            continue
        best = max(np.arange(0, 1.01, 0.1), key=lambda w: sum(sc(a.o, w * a.h + (1 - w) * a.g)))
        r = dict(system=sysname, station=c, hp=sites.get(c, {}).get("hp"), w=round(best, 1))
        for name, w in (("hybrid", 1.0), ("lightgbm", 0.0), ("blend50", 0.5), ("blend_w", best)):
            n, nl = sc(b.o, w * b.h + (1 - w) * b.g); r[name + "_nse"] = n; r[name + "_nse_log"] = nl
        rows.append(r)
t = pd.DataFrame(rows)
wc = float(t.w.median())
extra = []
for sysname, f in FILES.items():
    p = H / f.format(t=TAG)
    d = pd.read_csv(p, index_col=0, parse_dates=True) if p.exists() else None
    for r in t[t.system == sysname].itertuples():
        x = pd.concat([obs[r.station].rename("o"), d[r.station].rename("h"), d[r.station + "_lgb"].rename("g")], axis=1).dropna()["2024-01-01":]
        n, nl = sc(x.o, wc * x.h + (1 - wc) * x.g); extra.append((n, nl))
t["common_nse"], t["common_nse_log"] = zip(*extra); t.round(3).to_csv(H / f"blend{TAG}.csv", index=False)
print("common weight", wc); print(t.groupby("system")[[c for c in t.columns if c.endswith("nse") or c.endswith("nse_log")]].median().round(2).to_string()); print("all", t[[c for c in t.columns if c.endswith("nse") or c.endswith("log")]].median().round(3).to_dict())
hp = t[t.hp.fillna(0) >= 50]; lo = t[t.hp.fillna(0) < 50]; print("hp>=50:", len(hp), hp[["hybrid_nse", "lightgbm_nse", "blend_w_nse", "common_nse"]].median().round(2).to_dict(), "\nhp<50:", len(lo), lo[["hybrid_nse", "lightgbm_nse", "blend_w_nse", "common_nse"]].median().round(2).to_dict())
