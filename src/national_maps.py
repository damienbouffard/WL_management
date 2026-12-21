"""Maps of the national natural-flow hydrology (regional model v3): mean runoff, low-flow yield, drought and flood anomalies per catchment.

Catchments are nested (every catchment contains its upstream ones): they are drawn from the largest to the smallest so the small headwater
catchments stay visible. Input: data/Level2/national/q_sim_v5.npy and ids.csv, data/Level1/catchments/ezg_all.gpkg.
Output: figures/national_hydrology_maps.png, data/Level2/national/catchment_metrics.csv (annual runoff, Q347-like low flow, specific values, summer 2003/2018/2022 anomalies).
Run from the project root: python src/national_maps.py
"""
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
N = ROOT / "data/Level2/national"
ids = pd.read_csv(N / "ids.csv"); dates = pd.DatetimeIndex(pd.read_csv(N / "dates.csv")["date"])
Q = pd.DataFrame(np.load(N / "q_sim_v5.npy"), index=dates)
a = ids.area_km2.to_numpy()
spec = Q.mul(86.4 / a, axis=1)  # mm/day
M = pd.DataFrame({"EZGNR": ids.EZGNR, "area_km2": a})
M["runoff_mm_yr"] = (spec.mean() * 365.25).to_numpy()
M["q347_l_s_km2"] = (Q.groupby(Q.index.year).quantile(0.05).mean() / a * 1000).to_numpy()
summer = Q[Q.index.month.isin([6, 7, 8, 9])]
base = summer.groupby(summer.index.year).mean()
norm = base.drop(index=[2003, 2018, 2022]).mean()
for y in (2003, 2018, 2022):
    M[f"summer{y}_pct_of_normal"] = (100 * base.loc[y] / norm).to_numpy()
M.round(3).to_csv(N / "catchment_metrics.csv", index=False)
g = gpd.read_file(ROOT / "data/Level1/catchments/ezg_all.gpkg").set_index("EZGNR").loc[M.EZGNR].reset_index()
g = pd.concat([g, M.drop(columns=["EZGNR", "area_km2"])], axis=1).sort_values("area_km2", ascending=False)
border = gpd.read_file(ROOT / "data/Level1/catchments/country.gpkg")
fig, axs = plt.subplots(2, 2, figsize=(15, 10))
specs = [("runoff_mm_yr", "Mean annual runoff (mm/yr)", "viridis_r", (200, 3000)), ("q347_l_s_km2", "Low-flow yield, Q347 (l/s/km²)", "YlGnBu", (0, 30)),
         ("summer2018_pct_of_normal", "Summer 2018 flow, % of normal summer", "RdYlBu", (30, 150)), ("summer2003_pct_of_normal", "Summer 2003 flow, % of normal summer", "RdYlBu", (30, 150))]
for ax, (col, title, cmap, (lo, hi)) in zip(axs.flat, specs):
    g.plot(column=col, ax=ax, cmap=cmap, vmin=lo, vmax=hi, legend=True, legend_kwds={"shrink": 0.6}, linewidth=0)
    border.boundary.plot(ax=ax, color="k", lw=0.6); ax.set_title(title); ax.axis("off"); ax.set_xlim(2480000, 2840000); ax.set_ylim(1070000, 1300000)
fig.suptitle("Natural daily discharge of 9 129 Swiss catchments (>= 5 km²), regional model v5, 1999-2025", fontsize=13)
fig.tight_layout(); fig.savefig(ROOT / "figures/national_hydrology_maps.png", dpi=120)
print(M.describe().round(1).to_string())
