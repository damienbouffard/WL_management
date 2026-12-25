"""Comparison, per natural lake and year, of the four terms of a drought storage: inflow deficit from gauges, evaporation, residual outflow and the storage that balance requires.
Inputs: lake_inflow_deficit_years_*.csv (deficit of the gauged inflows below their Q347, hydrological year, Mm3; lower bound), storage_drought_by_lake_year.csv (May-November: Qmin,
evaporation E_cm, storage needed to hold Qmin = Rippl volume from the observed outflow and the lake balance, stock above the low-water limit), lake_catchments.csv (lake area).
Withdrawals (drinking water, irrigation, cooling) are NOT available as data and are not included.
Output: data/Level2/lake_inflows/lake_drought_volume_2026-12-25.csv (years 2000-2026 where both exist), figures/lake_drought_volume.png. Run from the project root."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
A = pd.read_csv(ROOT / "data/Level2/lake_inflows/lake_inflow_deficit_years_2026-12-25.csv"); A["lake"] = A.lake.replace({"Le Léman": "Léman"})
D = pd.read_csv(ROOT / "data/Level2/storage_drought_by_lake_year.csv"); cl = pd.read_csv(ROOT / "data/Level1/catchments/lake_catchments.csv").set_index("lake")
D["E_Mm3"] = D.E_cm / 100 * D.lake.map(cl.lake_km2)
M = D.merge(A.rename(columns={"hydro_year": "year", "deficit_Mm3": "inflow_deficit_Mm3"}), on=["lake", "year"], how="inner")
M["Qmin_Mm3_season"] = M.Qmin_m3s * 214 * 86400 / 1e6    # May-November, 214 days
out = []
for lake, g in M.groupby("lake"):
    w = g.loc[g.need_Mm3.idxmax()]
    out.append(dict(lake=lake, years=len(g), Qmin_m3s=g.Qmin_m3s.iloc[0], evap_median_Mm3=g.E_Mm3.median(), need_median_Mm3=g.need_Mm3.median(), need_worst_Mm3=w.need_Mm3, worst_year=int(w.year),
                    inflow_deficit_worst_year_Mm3=w.inflow_deficit_Mm3, evap_worst_year_Mm3=w.E_Mm3, inflow_deficit_max_Mm3=g.inflow_deficit_Mm3.max(), stock_above_low_Mm3=g.stock_above_low_Mm3.median(),
                    corr_need_vs_deficit=np.corrcoef(g.need_Mm3, g.inflow_deficit_Mm3)[0, 1] if g.need_Mm3.std() > 0 and g.inflow_deficit_Mm3.std() > 0 else np.nan, years_need_gt0=int((g.need_Mm3 > 0.5).sum())))
T = pd.DataFrame(out).sort_values("need_worst_Mm3", ascending=False); T.round(2).to_csv(ROOT / "data/Level2/lake_inflows/lake_drought_volume_2026-12-25.csv", index=False)
pd.set_option("display.width", 250); print(T.round(1).to_string(index=False))
fig, ax = plt.subplots(figsize=(10, 4.5)); x = np.arange(len(T)); w = 0.2
for k, (c, lab, col) in enumerate([("need_worst_Mm3", "storage needed to hold Qmin, worst year (balance)", "#c0392b"), ("evap_worst_year_Mm3", "evaporation May-Nov, same year", "#e69f00"),
                                     ("inflow_deficit_worst_year_Mm3", "deficit of gauged inflows below Q347, same year", "#1b6ca8"), ("stock_above_low_Mm3", "stock above the low-water limit (median, where defined)", "#7f8c8d")]):
    ax.bar(x + (k - 1.5) * w, T[c].fillna(0), w, label=lab, color=col)
ax.set_xticks(x, T.lake, rotation=30, ha="right"); ax.set_ylabel("Mm$^3$"); ax.set_yscale("symlog", linthresh=1); ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(ROOT / "figures/lake_drought_volume.png", dpi=140)
