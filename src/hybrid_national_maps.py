"""Maps of the national hybrid scenarios (data/Level2/national/hybrid_national_summary.csv): change of mean, winter (DJF), summer (JJA) and low flow (Q95) for +2 K, volume change for +10 % rain,
and the simulated glacier balance. Output figures/hybrid_national_scenarios.png. Run: python src/hybrid_national_maps.py"""
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
t = pd.read_csv(ROOT / "data/Level2/national/hybrid_national_summary.csv").set_index("EZGNR")
ch = lambda a, b, c: 100 * (t[f"{a}_{c}"] / t[f"{b}_{c}"].replace(0, np.nan) - 1)  # noqa: E731
t["d_mean"] = ch("warm2", "ref", "mean_m3s"); t["d_winter"] = ch("warm2", "ref", "winter_m3s"); t["d_summer"] = ch("warm2", "ref", "summer_m3s"); t["d_q95"] = ch("warm2", "ref", "q95_m3s"); t["d_rain"] = ch("rain10", "ref", "mean_m3s")
gf = pd.read_csv(ROOT / "data/Level1/catchments/glacier_features.csv").set_index("EZGNR")
t["glac"] = t.ref_glacier_balance_m_we.where((gf.glac_frac.reindex(t.index) >= 0.05) & (t.area_km2 <= 500))   # only glacier-dominated headwaters: the mean balance of a large river catchment says little
g = gpd.read_file(ROOT / "data/Level1/catchments/ezg_all.gpkg").set_index("EZGNR")[["geometry"]].join(t, how="inner").sort_values("area_km2", ascending=False); country = gpd.read_file(ROOT / "data/Level1/catchments/country.gpkg")
panels = [("d_mean", "Mean flow, +2 K (%)", -30, 30, "RdBu"), ("d_winter", "Winter flow DJF, +2 K (%)", -30, 30, "RdBu"), ("d_summer", "Summer flow JJA, +2 K (%)", -30, 30, "RdBu"),
          ("d_q95", "Low flow Q95, +2 K (%)", -30, 30, "RdBu"), ("d_rain", "Mean flow, +10 % rain (%)", 0, 20, "Blues"), ("glac", "Glacier balance 2000-2025, glacier-dominated catchments (m w.e./yr)", -2.0, 0.0, "RdYlBu")]
fig, ax = plt.subplots(2, 3, figsize=(15, 8.4), constrained_layout=True)
for a, (c, title, lo, hi, cm) in zip(ax.flat, panels):
    country.boundary.plot(ax=a, color="#666", lw=0.5); d = g.dropna(subset=[c]) if c != "glac" else g.dropna(subset=["glac"])
    p = d.plot(column=c, ax=a, cmap=cm, vmin=lo, vmax=hi, linewidth=0, legend=True, legend_kwds=dict(shrink=0.6)); a.set_axis_off(); a.set_title(title, fontsize=10)
fig.suptitle("Hybrid model, all 9,129 catchments (2000-2025): reference run and sensitivity to +2 K and +10 %% rain; median change of mean flow %+.1f %%, winter %+.1f %%, summer %+.1f %%" % tuple(t[c].median() for c in ("d_mean", "d_winter", "d_summer")), fontsize=10)
fig.savefig(ROOT / "figures/hybrid_national_scenarios.png", dpi=130); print("saved")
