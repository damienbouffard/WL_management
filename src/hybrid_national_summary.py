"""Joint national test of the hybrid model: four spatial blocks (natb0..natb3, hybrid_basins.py), each left out of training and scored 2024-2026, all stations once.
Summary by block, hydropower class and glacier class; hybrid against LightGBM (same training stations). Run: python src/hybrid_national_summary.py [tag]
Output: data/Level2/hybrid/national_summary{tag}.csv (per station) and national_summary_groups{tag}.csv"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent; H = ROOT / "data/Level2/hybrid"; TAG = sys.argv[1] if len(sys.argv) > 1 else "_gd_hr_lq_go"
sites = {r["id"]: r for r in json.load(open(ROOT / "data/Level2/dashboard_v2/sites.json"))["rows"]}
st = pd.read_csv(ROOT / "data/Level1/catchments/glacier_features.csv") if (ROOT / "data/Level1/catchments/glacier_features.csv").exists() else None
rows = []
for i in range(4):
    f = H / f"natb{i}{TAG}_scores.csv"
    if not f.exists():
        continue
    s = pd.read_csv(f, dtype={"station": str}); s = s[s.period == "2024-2026"]; w = s.pivot(index="station", columns="model", values=["nse", "nse_log", "vol", "low", "peak"]); w.columns = [f"{a}_{b.replace(' ', '')}" for a, b in w.columns]; w["block"] = i; rows.append(w.reset_index())
t = pd.concat(rows, ignore_index=True); t["hp"] = t.station.map(lambda x: sites.get(x, {}).get("hp")); t["area"] = t.station.map(lambda x: sites.get(x, {}).get("area"))
t.round(3).to_csv(H / f"national_summary{TAG}.csv", index=False)
g = {"all": t, "hydropower < 50 %": t[t.hp.fillna(0) < 50], "hydropower >= 50 %": t[t.hp.fillna(0) >= 50], "area < 100 km2": t[t.area < 100], "area >= 100 km2": t[t.area >= 100]}
for i in range(4):
    g[f"block {i}"] = t[t.block == i]
out = pd.DataFrame({k: dict(n=len(v), hybrid_nse=v.nse_hybrid.median(), lightgbm_nse=v.nse_LightGBM.median(), hybrid_nse_log=v.nse_log_hybrid.median(), lightgbm_nse_log=v.nse_log_LightGBM.median(), hybrid_vol_abs=v.vol_hybrid.abs().median(), lightgbm_vol_abs=v.vol_LightGBM.abs().median(),
                       hybrid_low_bias=v.low_hybrid.median(), lightgbm_low_bias=v.low_LightGBM.median(), hybrid_peak_bias=v.peak_hybrid.median(), lightgbm_peak_bias=v.peak_LightGBM.median(), share_hybrid_better=(v.nse_hybrid > v.nse_LightGBM).mean()) for k, v in g.items()}).T
out.round(3).to_csv(H / f"national_summary_groups{TAG}.csv"); print(out.round(2).to_string())
