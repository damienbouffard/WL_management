"""Discharge and water temperature of one catchment from the national models (A for discharge, C national version for temperature).
Usage: python src/catchment_series_figure.py EZGNR "Name" [slug]
Outputs: figures/<slug>_discharge_temperature.png, data/Level2/catchment_series/<slug>_2026-12-25.csv
No calibration: the catchment has no gauge in this use, so the numbers are those of the regional model at an ungauged reach."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
ezg = int(sys.argv[1]); name = sys.argv[2]; slug = sys.argv[3] if len(sys.argv) > 3 else name.lower().replace(" ", "_")
N = ROOT / "data/Level2/national"
ids = pd.read_csv(N / "ids.csv"); col = int(np.flatnonzero(ids.EZGNR.to_numpy() == ezg)[0]); area = float(ids.area_km2.iloc[col])
q = pd.Series(np.load(N / "q_sim_v7.npy", mmap_mode="r")[:, col], index=pd.to_datetime(pd.read_csv(N / "dates.csv")["date"]), name="Q_m3s")
t = pd.Series(np.load(N / "wt_v3n.npy", mmap_mode="r")[:, col], index=pd.to_datetime(pd.read_csv(N / "wt_v3n_dates.csv")["date"]), name="T_degC")
out = ROOT / "data/Level2/catchment_series"; out.mkdir(exist_ok=True)
O = pd.read_csv(N / "catchment_outlets_2026-12-25.csv").set_index("EZGNR").loc[ezg]
lon, lat = float(O.lon), float(O.lat)
df = pd.concat([q, t], axis=1); df["lon"] = lon; df["lat"] = lat; df["outlet_x_LV95"] = float(O.outlet_x); df["outlet_y_LV95"] = float(O.outlet_y)
df.to_csv(out / f"{slug}_2026-12-25.csv", float_format="%.3f")
fig, ax = plt.subplots(2, 2, figsize=(11, 7))
r = q.loc["2024-10-01":]; ax[0, 0].plot(r.index, r, lw=1, color="#1b6ca8"); ax[0, 0].set_ylabel("discharge (m$^3$/s)"); ax[0, 0].set_title("Discharge, daily, since October 2024")
mo = q.loc[:"2025-12-31"].groupby(q.loc[:"2025-12-31"].index.month)
ax[0, 1].fill_between(range(1, 13), mo.quantile(0.1), mo.quantile(0.9), color="#bcd6ea", label="10-90 % of the days"); ax[0, 1].plot(range(1, 13), mo.median(), color="#1b6ca8", label="median"); ax[0, 1].plot(range(1, 13), mo.mean(), "--", color="#555", label="mean")
ax[0, 1].set_xticks(range(1, 13)); ax[0, 1].set_title("Regime of the discharge, 1999-2025"); ax[0, 1].set_ylabel("m$^3$/s"); ax[0, 1].legend(fontsize=8, frameon=False)
ax[1, 0].plot(t.index, t, lw=1, color="#c0392b"); ax[1, 0].set_ylabel("temperature ($^\\circ$C)"); ax[1, 0].set_title("Water temperature, daily, since October 2024")
tm = t.groupby(t.index.month); ax[1, 1].plot(range(1, 13), tm.mean().reindex(range(1, 13)), "o-", color="#c0392b"); ax[1, 1].set_xticks(range(1, 13)); ax[1, 1].set_title("Mean temperature by month, Oct 2024 - Nov 2026"); ax[1, 1].set_ylabel("$^\\circ$C")
for a in ax.flat:
    a.grid(alpha=0.25)
for a in (ax[0, 0], ax[1, 0]):
    a.tick_params(axis="x", labelrotation=30)
fig.suptitle(f"{name} (catchment {ezg}, {area:.1f} km$^2$; predicted at the outlet {lat:.4f} N, {lon:.4f} E): regional models, no gauge, no calibration", fontsize=10)
fig.tight_layout(); fig.savefig(ROOT / f"figures/{slug}_discharge_temperature.png", dpi=140)
print(q.describe().round(3).to_string()); print(t.describe().round(2).to_string()); print("mean flow", round(q.mean(), 3), "Q347", round(q.quantile(0.03), 3), "max", round(q.max(), 2), q.idxmax().date())
