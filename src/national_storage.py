"""Storage need per catchment from the natural daily discharge of the regional model (data/Level2/national/q_sim_v5.npy, 1999-2025).

DROUGHT: reference low flow Qref = Q347 (mean over years of the 5th percentile of daily discharge). Per year, May-October:
         deficit = sum (Qref - Q)+ dt  (Mm3) and the Rippl storage = largest rise of the cumulative deficit (volume to hold Qref all season).
FLOOD:   reference Q10 = mean annual maximum. Per year, volume above Q10 (Mm3), and the 7-day volume above Q10 (what a retention of one week would cut).
Natural flow: no lakes, hydropower or abstraction. Per-year values are for the worst of the 4 drought years (2003, 2015, 2018, 2022) and for the 1999-2025 mean.
Output: data/Level2/national/storage_by_catchment.csv, figures/national_storage_maps.png
Run from the project root: python src/national_storage.py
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
qref = Q.groupby(Q.index.year).quantile(0.05).mean()
q10 = Q.groupby(Q.index.year).max().mean()
S = Q[Q.index.month.isin(range(5, 11))]
dfc = ((qref - S).clip(lower=0) * 86400 / 1e6)
rippl = {}
for y, g in S.groupby(S.index.year):
    c = ((qref - g).fillna(0) * 86400 / 1e6).cumsum()
    rippl[y] = (c - c.cummin()).max()
rippl = pd.DataFrame(rippl).T
dd = dfc.groupby(dfc.index.year).sum()
fl = ((Q - q10).clip(lower=0) * 86400 / 1e6); fl = fl.groupby(fl.index.year).sum()
dry = [2003, 2015, 2018, 2022]
out = pd.DataFrame({"EZGNR": ids.EZGNR, "area_km2": ids.area_km2, "Q347_m3s": qref.to_numpy(), "Q_flood_ref_m3s": q10.to_numpy(),
                    "deficit_mean_Mm3": dd.mean().to_numpy(), "deficit_worst_dry_Mm3": dd.loc[dry].max().to_numpy(), "rippl_worst_dry_Mm3": rippl.loc[dry].max().to_numpy(),
                    "rippl_worst_dry_mm": (rippl.loc[dry].max() * 1000 / ids.area_km2.to_numpy()).to_numpy(), "flood_vol_above_ref_mean_Mm3": fl.mean().to_numpy(), "flood_vol_above_ref_max_Mm3": fl.max().to_numpy()})
out.round(4).to_csv(N / "storage_by_catchment.csv", index=False)
print(out.describe().round(2).T[["mean", "50%", "max"]].to_string())
g = gpd.read_file(ROOT / "data/Level1/catchments/ezg_all.gpkg").set_index("EZGNR").loc[out.EZGNR].reset_index()
g = pd.concat([g.drop(columns=["area_km2"], errors="ignore"), out.drop(columns="EZGNR")], axis=1).sort_values("area_km2", ascending=False)
border = gpd.read_file(ROOT / "data/Level1/catchments/country.gpkg")
fig, axs = plt.subplots(1, 2, figsize=(15, 5.5))
for ax, (c, t, cm, hi) in zip(axs, [("rippl_worst_dry_mm", "Drought: storage to hold Q347, worst of 2003/2015/2018/2022 (mm over catchment)", "YlOrRd", 60),
                                    ("flood_vol_above_ref_max_Mm3", "Flood: largest yearly volume above the mean annual maximum (Mm³)", "Blues", 20)]):
    g.plot(column=c, ax=ax, cmap=cm, vmin=0, vmax=hi, legend=True, legend_kwds={"shrink": 0.6}, linewidth=0)
    border.boundary.plot(ax=ax, color="k", lw=0.5); ax.set_title(t, fontsize=9); ax.axis("off"); ax.set_xlim(2480000, 2840000); ax.set_ylim(1070000, 1300000)
fig.tight_layout(); fig.savefig(ROOT / "figures/national_storage_maps.png", dpi=120)
