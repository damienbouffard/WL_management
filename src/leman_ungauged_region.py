"""Léman: inflow of the ungauged land area predicted by the regional model, compared with the inflow implied by the water balance.

Ungauged land = catchment of the Rhône at Geneva - Rhône at Porte du Scex - lake - 4 gauged tributaries (Veveyse, Venoge, Aubonne,
Promenthouse). The Grande Eau is NOT a separate inflow: it joins the Rhône upstream of Porte du Scex.
Balance:  R = Qnet - Q_Scex   (Qnet = A dh/dt + Q_out, from leman_balance.py)
Estimate: H = Q_4 tributaries (observed) + Q_ungauged (regional model) + P_lake * A_lake      (lake evaporation E is not included)
Check:    R - H should be about -E * A_lake (seasonal, negative) if the ungauged inflow is right.

Static descriptors of the ungauged land are obtained by area-weighted differencing of the BAFU catchment descriptors (the lake is counted
as unproductive area). Because min/max altitude cannot be differenced, a reduced model without min_z and max_z is used (and cross-validated).
Run from the project root: python src/leman_ungauged_region.py
"""
import glob
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
import shapely
import xarray as xr
from sklearn.cluster import KMeans

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
from regional_features import all_features, snow_model

ROOT = Path(__file__).resolve().parent.parent
TRIB4 = ["2486", "2432", "2433", "2493"]
SCEX, GENEVA = "2009", "2606"

# ---------- region geometry ----------
cat = gpd.read_file(ROOT / "data/Level1/catchments/station_catchments.gpkg").set_index("station")
lk = gpd.read_file(ROOT / "data/Level1/catchments/lakes.gpkg")
lake = lk[lk.Gewaessername.str.contains("Léman", na=False)].geometry.union_all()
reg = cat.loc[GENEVA].geometry.difference(cat.loc[SCEX].geometry).difference(lake)
for t in TRIB4:
    reg = reg.difference(cat.loc[t].geometry)
reg = shapely.force_2d(reg)
A_ung, A_lake = reg.area / 1e6, lake.area / 1e6
print(f"ungauged land {A_ung:.0f} km2, lake {A_lake:.0f} km2")


def grid_mean(pattern, var, geoms):
    files = sorted(glob.glob(str(ROOT / pattern)))
    g0 = xr.open_dataset(files[0])
    xx, yy = np.meshgrid(g0["E"].values, g0["N"].values)
    masks = []
    for g in geoms:
        g = shapely.force_2d(g)
        x0, y0, x1, y1 = g.bounds
        sel = (xx >= x0 - 1000) & (xx <= x1 + 1000) & (yy >= y0 - 1000) & (yy <= y1 + 1000)
        m = np.zeros(xx.shape, bool)
        m[sel] = shapely.contains_xy(g, xx[sel], yy[sel])
        masks.append(m)
    out, dates = [[] for _ in geoms], []
    for f in files:
        a = xr.open_dataset(f)
        v = a[var].values
        dates.append(a["time"].values)
        for i, m in enumerate(masks):
            out[i].append(np.nanmean(v[:, m], axis=1))
    idx = pd.DatetimeIndex(np.concatenate(dates), name="date")
    cover = [float(np.isfinite(xr.open_dataset(files[0])[var].values[0][m]).mean()) for m in masks]
    return [pd.Series(np.concatenate(o), index=idx) for o in out], cover, [int(m.sum()) for m in masks]


(P_reg, P_lake), cov_p, n_p = grid_mean("data/Level0/meteoswiss_rhiresd/*.nc", "RhiresD", [reg, lake])
(T_reg,), cov_t, _ = grid_mean("data/Level0/meteoswiss_tabsd/*.nc", "TabsD", [reg])
print(f"rain cells: region {n_p[0]} (cover {cov_p[0]:.2f}), lake {n_p[1]}; temperature cover {cov_t[0]:.2f}")
sn = snow_model(T_reg.to_numpy(), P_reg.to_numpy()); sn.index = P_reg.index

# ---------- static descriptors of the region by differencing ----------
st = pd.read_csv(ROOT / "data/Level1/catchments/station_catchments.csv", dtype={"station": str}).set_index("station")
cols = ["mean_z", "mean_s", "AS_Siedlungsflaechen", "AS_Landwirtschaftsflaechen", "AS_bestockteFlaechen", "AS_unproduktiveFlaechen"]
tot = st.loc[GENEVA, "area_km2"] * st.loc[GENEVA, cols]
tot -= st.loc[SCEX, "area_km2"] * st.loc[SCEX, cols]
for t in TRIB4:
    tot -= st.loc[t, "area_km2"] * st.loc[t, cols]
lake_row = pd.Series({"mean_z": 372.0, "mean_s": 0.0, "AS_Siedlungsflaechen": 0, "AS_Landwirtschaftsflaechen": 0, "AS_bestockteFlaechen": 0, "AS_unproduktiveFlaechen": 100.0})
tot -= A_lake * lake_row
stat = tot / A_ung
stat["area_km2"] = A_ung
stat["rain_mean_annual_mm"] = P_reg.mean() * 365.25
print("static descriptors of the ungauged land:\n", stat.round(1).to_string())

# ---------- training data (same as regional_model.py) ----------
rs = pd.read_csv(ROOT / "data/Level2/regional_stations.csv", dtype={"station": str})
rain = pd.read_csv(ROOT / "data/Level2/catchment_rain_daily.csv", index_col=0, parse_dates=True)
T = pd.read_csv(ROOT / "data/Level2/catchment_tabs_daily.csv", index_col=0, parse_dates=True)
SN = pd.read_csv(ROOT / "data/Level2/catchment_snow_daily.csv", dtype={"station": str}, parse_dates=["date"])
SN = {k: g.set_index("date") for k, g in SN.groupby("station")}
tab = pd.read_csv(ROOT / "data/Level2/regional_table.csv", dtype={"station": str}, parse_dates=["date"])
dom = rs[(rs.link_quality == "good") & (rs.area_km2 >= 10) & rs.runoff_ratio.between(0.3, 1.2)]
STATIC_R = ["area_km2", "mean_z", "mean_s", "AS_Siedlungsflaechen", "AS_Landwirtschaftsflaechen", "AS_bestockteFlaechen",
            "AS_unproduktiveFlaechen", "rain_mean_annual_mm"]
fr = []
for s in dom.station:
    f = all_features(rain[s], T[s], SN[s]); f["station"] = s; f.index.name = "date"; fr.append(f.reset_index())
X = pd.concat(fr).merge(tab, on=["station", "date"]).merge(dom[["station", "x", "y"] + STATIC_R], on="station").dropna(subset=["Psum90"])
X["y"] = np.sqrt(X["Q"] * 86.4 / X["area_km2"])
FEATS = [c for c in X.columns if c.startswith(("P", "API", "T0", "Tmean", "swe", "melt", "W0", "Wsum", "WAPI", "doy"))] + STATIC_R
FEATS = [c for c in FEATS if c not in ("Q", "P")]
PARAMS = dict(n_estimators=500, learning_rate=0.05, num_leaves=63, min_child_samples=300, subsample=0.7, subsample_freq=1,
              colsample_bytree=0.8, reg_lambda=5.0, n_jobs=-1, verbose=-1)

# cross-validation of the reduced model (spatial blocks), to document the cost of dropping min_z / max_z
loc = dom.set_index("station")[["x", "y"]]
blk = pd.Series(KMeans(8, n_init=10, random_state=0).fit_predict(loc), index=loc.index)
X["block"] = X["station"].map(blk)
X["Qcv"] = np.nan
for b in sorted(X.block.unique()):
    m = lgb.LGBMRegressor(**PARAMS).fit(X.loc[X.block != b, FEATS], X.loc[X.block != b, "y"])
    te = X.block == b
    X.loc[te, "Qcv"] = np.clip(m.predict(X.loc[te, FEATS]), 0, None) ** 2 * X.loc[te, "area_km2"] / 86.4
nse = X.groupby("station").apply(lambda g: 1 - ((g.Q - g.Qcv) ** 2).sum() / ((g.Q - g.Q.mean()) ** 2).sum())
print(f"reduced model (no min/max altitude), spatial CV: median NSE {nse.median():.2f} (quartiles {nse.quantile(.25):.2f}-{nse.quantile(.75):.2f}); "
      "full v2 model: 0.71 (0.53-0.79)")

final = lgb.LGBMRegressor(**PARAMS).fit(X[FEATS], X["y"])
F = all_features(P_reg, T_reg, sn)
for k, v in stat.items():
    F[k] = v
F = F.dropna(subset=["Psum90"])
Q_ung = pd.Series(np.clip(final.predict(F[FEATS]), 0, None) ** 2 * A_ung / 86.4, index=F.index, name="Q_ung")
print(f"predicted ungauged inflow: mean {Q_ung.mean():.1f} m3/s ({Q_ung.mean()*86.4/A_ung*365.25:.0f} mm/yr over {A_ung:.0f} km2; P = {P_reg.mean()*365.25:.0f} mm/yr)")

# ---------- comparison with the balance ----------
def q_obs(s):
    df = pd.read_csv(ROOT / f"data/Level0/bafu/daily/{s}_daily.csv", parse_dates=["timestamp_utc"])
    df = df[df.parameter == "Q"]
    i = df.timestamp_utc.dt.tz_convert("Europe/Zurich").dt.tz_localize(None).dt.floor("D")
    return pd.Series(df.value.to_numpy(), index=i)[lambda x: ~x.index.duplicated()]


q4 = pd.concat([q_obs(s) for s in TRIB4], axis=1).sum(axis=1, min_count=4).rename("Q_trib4")
bal = pd.read_csv(ROOT / "data/Level2/leman_balance_daily.csv", index_col=0, parse_dates=True)
d = pd.concat([bal[["Qnet", "Q_rhone"]], q4, Q_ung, (P_lake * A_lake / 86.4).rename("P_lake")], axis=1).loc["2014-04-01":"2025-12-31"].dropna()
d["R"] = d["Qnet"] - d["Q_rhone"]
d["H"] = d["Q_trib4"] + d["Q_ung"] + d["P_lake"]
d["diff"] = d["R"] - d["H"]
c_, k_ = -9.2, 4.57  # old test: residual = c + k * (5 tributaries incl. Grande Eau), fitted 1985-2010
q5 = pd.concat([q_obs(s) for s in TRIB4 + ["2203"]], axis=1).sum(axis=1, min_count=5)
d["R_old"] = (c_ + k_ * q5).reindex(d.index)
w = d.resample("W").mean().dropna()
nse = lambda o, s: 1 - ((o - s) ** 2).sum() / ((o - o.mean()) ** 2).sum()
print(f"\nweekly means 2014-04..2025-12 ({len(w)} weeks): mean R {w.R.mean():.1f}, H {w.H.mean():.1f}, old {w.R_old.mean():.1f} m3/s")
print(f"  regional model: H (without E)        NSE {nse(w.R, w.H):.2f}  RMSE {np.sqrt(((w.R-w.H)**2).mean()):.1f}  bias {w.H.mean()-w.R.mean():+.1f} m3/s")
print(f"  regional model, bias removed        NSE {nse(w.R, w.H + (w.R-w.H).mean()):.2f}")
print(f"  old test (c + k x 5 tributaries)    NSE {nse(w.R, w.R_old):.2f}  RMSE {np.sqrt(((w.R-w.R_old)**2).mean()):.1f}")
print("  components (mean m3/s): tributaries(4) %.1f, ungauged land %.1f, rain on lake %.1f; R - H = %.1f -> implied lake evaporation %.0f mm/yr" % (
    d.Q_trib4.mean(), d.Q_ung.mean(), d.P_lake.mean(), d["diff"].mean(), -d["diff"].mean() * 86.4 / A_lake * 365.25))
mon = d["diff"].groupby(d.index.month).mean()
print("  monthly mean of R - H (m3/s), expected = -E*A (about -3 to -35):", mon.round(1).to_dict())
d.to_csv(ROOT / "data/Level2/leman_ungauged_prediction.csv", float_format="%.3f")

fig, ax = plt.subplots(2, 2, figsize=(14, 8))
w2 = d.loc["2021-05-01":"2024-12-31"].resample("W").mean()
ax[0, 0].plot(w2.index, w2["R"], "k", lw=1.2, label="Balance: Qnet - Rhône (weekly)")
ax[0, 0].plot(w2.index, w2["H"], lw=1, label="Observed tributaries (4) + regional model + rain on lake")
ax[0, 0].plot(w2.index, w2["R_old"], lw=0.8, alpha=0.8, label="Old test: c + k x 5 tributaries")
ax[0, 0].set_ylabel("m$^3$ s$^{-1}$"); ax[0, 0].legend(fontsize=7)
ax[0, 1].scatter(w["H"], w["R"], s=5, alpha=0.5, label="regional model"); ax[0, 1].scatter(w["R_old"], w["R"], s=5, alpha=0.4, label="old test")
lim = [0, w[["H", "R", "R_old"]].max().max()]; ax[0, 1].plot(lim, lim, "k--", lw=0.8); ax[0, 1].legend(fontsize=7)
ax[0, 1].set_xlabel("Estimate (m$^3$ s$^{-1}$)"); ax[0, 1].set_ylabel("Balance (m$^3$ s$^{-1}$)")
ax[1, 0].bar(mon.index, mon.values, color="C3"); ax[1, 0].axhline(0, color="k", lw=0.5)
ax[1, 0].set_xlabel("Month"); ax[1, 0].set_ylabel("R - H (m$^3$ s$^{-1}$)"); ax[1, 0].set_title("Remainder = -(lake evaporation) + errors", fontsize=9)
comp = d[["Q_trib4", "Q_ung", "P_lake"]].groupby(d.index.month).mean()
comp.plot.bar(stacked=True, ax=ax[1, 1], rot=0, color=["C2", "C0", "C9"]); ax[1, 1].set_xlabel("Month"); ax[1, 1].set_ylabel("m$^3$ s$^{-1}$")
ax[1, 1].set_title("Mean components of the inflow besides the Rhône", fontsize=9); ax[1, 1].legend(["4 tributaries (obs.)", "ungauged land (model)", "rain on lake"], fontsize=7)
fig.tight_layout(); fig.savefig(ROOT / "figures/leman_ungauged_inflow.png", dpi=150)
