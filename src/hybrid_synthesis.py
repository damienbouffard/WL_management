"""One table for the six systems of the hybrid model (test 2024-2026, catchments left out of training).
Per system: NSE and log NSE of the hybrid and of LightGBM at the systems' gauges, the median over the other left-in stations, and the glacier mass balance
(simulated minus observed, m w.e. per year, mean over the gauged glacier catchments). Usage: python src/hybrid_synthesis.py [tag]   (default _gd_hr_lq; _gd_hr_lq_go for the geodetic glacier term)
Output: data/Level2/hybrid/synthesis{tag}.csv"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
H = ROOT / "data/Level2/hybrid"
TAG = sys.argv[1] if len(sys.argv) > 1 else "_gd_hr_lq"
SYS = {"Aare": ("scores_aare{t}.csv", "check_glacier{t}.csv", "scores_other{t}.csv"), "Reuss": ("reuss{t}_scores.csv", "reuss{t}_glacier.csv", "reuss{t}_scores_other.csv"),
       "Rhone": ("rhone{t}_scores.csv", "rhone{t}_glacier.csv", "rhone{t}_scores_other.csv"), "Limmat": ("limmat{t}_scores.csv", "limmat{t}_glacier.csv", "limmat{t}_scores_other.csv"),
       "Alpine Rhine": ("rhine{t}_scores.csv", "rhine{t}_glacier.csv", "rhine{t}_scores_other.csv"), "Ticino": ("ticino{t}_scores.csv", "ticino{t}_glacier.csv", "ticino{t}_scores_other.csv")}
rows = []
for name, (a, g, o) in SYS.items():
    fa, fg, fo = (H / x.format(t=TAG) for x in (a, g, o))
    if not fa.exists():
        continue
    s = pd.read_csv(fa); s = s[s.period == "2024-2026"]; hy = s[s.model.str.startswith("hybrid")].groupby("station")[["nse", "nse_log"]].first(); lg = s[s.model == "LightGBM"].groupby("station")[["nse", "nse_log"]].first()
    r = dict(system=name, gauges=len(hy), hybrid_nse=hy.nse.median(), lightgbm_nse=lg.nse.median(), hybrid_nse_log=hy.nse_log.median(), lightgbm_nse_log=lg.nse_log.median())
    if fo.exists():
        t = pd.read_csv(fo); t = t[t.period == "2024-2026"]; r["others_hybrid_nse"] = t[t.model == "hybrid"].nse.median(); r["others_lightgbm_nse"] = t[t.model == "LightGBM"].nse.median()
    if fg.exists() and fg.stat().st_size > 5:
        d = pd.read_csv(fg); d = d[d.area_km2 >= 3]; r["glacier_bias_m_we_yr"] = (d.simulated_m_we - d.observed_m_we).mean() if len(d) else float("nan")
    rows.append(r)
t = pd.DataFrame(rows).round(2); t.to_csv(H / f"synthesis{TAG}.csv", index=False); print(t.to_string(index=False))
