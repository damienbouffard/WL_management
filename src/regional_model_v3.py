"""Regional rain-runoff model v3: LightGBM on specific discharge, 1999-2025, hypsometric bands as glacier proxy.

Training period 1999-2025 (floods of 1999 and 2005, drought of 2003). Static descriptors are available for ANY BAFU catchment
(data/Level1/catchments/ezg_all_static.csv), so the model can be applied to ungauged rivers.
Two domains are compared on the same held-out stations (spatial block CV, 8 KMeans blocks):
  A  'natural'   : runoff ratio 0.3-1.2, as v2 (glacier-fed and diverted catchments excluded)
  B  'extended'  : good link, area >= 10 km2, link area within 10 % of CAMELS-CH, runoff ratio 0.25-1.8, hydropower turbine capacity
                   below 0.5 x mean flow (strongly regulated catchments excluded), glacier-fed ones included.
Scores: NSE, KGE, NSE of log(Q) (low flows), bias of Q95 (low-flow quantile, drought) and of the annual maximum (floods).
Outputs: data/Level2/regional_v3_cv_scores.csv, regional_v3_cv_predictions.csv, models/regional_v3.txt, figures/regional_v3_cv.png
Run from the project root: python src/regional_model_v3.py
"""
import sys
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parent))
from regional_features import all_features

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
st = pd.read_csv(ROOT / "data/Level2/regional_stations.csv", dtype={"station": str})
stat = pd.read_csv(ROOT / "data/Level1/station_static.csv", dtype={"station": str})[["station", "camels_area_km2", "glac_frac", "hp_qturb", "reservoir_cap", "karst_perc"]]
ez = pd.read_csv(ROOT / "data/Level1/catchments/ezg_all_static.csv")
BANDS = ["x_300", "x300_600", "x600_900", "x900_1200", "x1200_1500", "x1500_2000", "x2000_2500", "x2500_3000", "x3000_"]
st = st.merge(stat, on="station", how="left").merge(ez[["EZGNR"] + BANDS + ["CLC_Wasserflaechen"]], on="EZGNR", how="left")
st["area_ok"] = (st.camels_area_km2.isna()) | ((st.area_km2 / st.camels_area_km2).between(0.9, 1.1))
st["hp_ratio"] = st.hp_qturb / st.Q_mean
good = (st.link_quality == "good") & (st.area_km2 >= 10) & st.area_ok
st["dom_A"] = good & st.runoff_ratio.between(0.3, 1.2)
st["dom_B"] = good & st.runoff_ratio.between(0.25, 1.8) & ~(st.hp_ratio > 0.5)
st["dom_C"] = st.dom_A | st.dom_B
st.to_csv(ROOT / "data/Level1/station_domain.csv", index=False, float_format="%.4f")
print("domain A:", st.dom_A.sum(), "stations; domain B:", st.dom_B.sum(), "; B glacier-fed (>5 %):", (st.dom_B & (st.glac_frac > 0.05)).sum())
dom = st[st.dom_C].copy()

STATIC = ["area_km2", "mean_z", "mean_s", "min_z", "max_z", "AS_Siedlungsflaechen", "AS_Landwirtschaftsflaechen", "AS_bestockteFlaechen",
          "AS_unproduktiveFlaechen", "rain_mean_annual_mm"] + BANDS
rain = pd.read_csv(ROOT / "data/Level2/catchment_rain_daily.csv", index_col=0, parse_dates=True)
T = pd.read_csv(ROOT / "data/Level2/catchment_tabs_daily.csv", index_col=0, parse_dates=True)
SN = pd.read_csv(ROOT / "data/Level2/catchment_snow_daily.csv", dtype={"station": str}, parse_dates=["date"])
SN = {k: g.set_index("date") for k, g in SN.groupby("station")}
tab = pd.read_csv(ROOT / "data/Level2/regional_table.csv", dtype={"station": str}, parse_dates=["date"])
tab = tab[tab.station.isin(dom.station)]
frames = []
for s in dom.station:
    f = all_features(rain[s], T[s], SN[s]); f["station"] = s; f.index.name = "date"; frames.append(f.reset_index())
X = pd.concat(frames).merge(tab, on=["station", "date"]).merge(dom[["station", "x", "y", "dom_A", "dom_B", "dom_C"] + STATIC], on="station")
X = X.dropna(subset=["Psum90", "Wsum60"])
X["y"] = np.sqrt(X["Q"] * 86.4 / X["area_km2"])
DYN = [c for c in X.columns if c.startswith(("P", "API", "T0", "Tmean", "swe", "melt", "W0", "Wsum", "WAPI", "doy"))]
DYN = [c for c in DYN if c not in ("Q",)]
FEATS = DYN + STATIC
print(len(X), "rows;", X.station.nunique(), "stations;", len(FEATS), "features", flush=True)
loc = dom.set_index("station")[["x", "y"]]
blk = pd.Series(KMeans(8, n_init=10, random_state=0).fit_predict(loc), index=loc.index)
X["block"] = X["station"].map(blk)
PARAMS = dict(n_estimators=500, learning_rate=0.05, num_leaves=63, min_child_samples=300, subsample=0.7, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, n_jobs=-1, verbose=-1)
runs = {"A natural": X.dom_A, "B extended": X.dom_B, "C union": X.dom_C}
pred = {k: pd.Series(np.nan, index=X.index) for k in runs}
for b in sorted(X.block.unique()):
    for name, d in runs.items():
        tr, te = d & (X.block != b), d & (X.block == b)
        if te.sum() == 0:
            continue
        m = lgb.LGBMRegressor(**PARAMS).fit(X.loc[tr, FEATS], X.loc[tr, "y"])
        pred[name][te] = np.clip(m.predict(X.loc[te, FEATS]), 0, None) ** 2
    print("block", b, flush=True)


def metrics(o, s):
    nse = 1 - ((o - s) ** 2).sum() / ((o - o.mean()) ** 2).sum()
    r = np.corrcoef(o, s)[0, 1]
    kge = 1 - np.sqrt((r - 1) ** 2 + (s.std() / o.std() - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2)
    e = 1e-2 * o.mean()
    lo, ls = np.log(o + e), np.log(s + e)
    nse_log = 1 - ((lo - ls) ** 2).sum() / ((lo - lo.mean()) ** 2).sum()
    return nse, kge, nse_log


rows = []
for name in runs:
    X[f"Qsim_{name}"] = pred[name] * X["area_km2"] / 86.4
    for s, g in X[X[f"Qsim_{name}"].notna()].groupby("station"):
        o, sm = g["Q"].to_numpy(), g[f"Qsim_{name}"].to_numpy()
        nse, kge, nl = metrics(o, sm)
        q95o, q95s = np.quantile(o, 0.05), np.quantile(sm, 0.05)  # Q95 = flow exceeded 95 % of days = 5th percentile
        ymax = g.groupby(g.date.dt.year).agg(o=("Q", "max"), s=(f"Qsim_{name}", "max"))
        rows.append((name, s, nse, kge, nl, 100 * (q95s / q95o - 1), 100 * (ymax.s.mean() / ymax.o.mean() - 1), 100 * (sm.sum() / o.sum() - 1)))
sc = pd.DataFrame(rows, columns=["model", "station", "NSE", "KGE", "NSE_log", "Q95_bias_pct", "annual_max_bias_pct", "volume_bias_pct"]).merge(dom[["station", "label", "area_km2", "mean_z", "glac_frac"]], on="station")
sc.to_csv(ROOT / "data/Level2/regional_v3_cv_scores.csv", index=False, float_format="%.3f")
X[["station", "date", "Q"] + [f"Qsim_{k}" for k in runs]].to_csv(ROOT / "data/Level2/regional_v3_cv_predictions.csv", index=False, float_format="%.3f")
pd.set_option("display.width", 200)
print(sc.groupby("model")[["NSE", "KGE", "NSE_log", "Q95_bias_pct", "annual_max_bias_pct", "volume_bias_pct"]].median().round(2).to_string())
common = set(sc[sc.model == "A natural"].station)
print("on the stations common to both domains:")
print(sc[sc.station.isin(common)].groupby("model")[["NSE", "KGE", "NSE_log", "Q95_bias_pct", "annual_max_bias_pct"]].median().round(2).to_string())
gl = sc[(sc.model == "C union")]
print("C by glacier cover:", gl.groupby(pd.cut(gl.glac_frac, [-1, 0.01, 0.05, 1]))[["NSE", "NSE_log", "Q95_bias_pct", "annual_max_bias_pct"]].median().round(2).to_string())

# final model on all domain-B stations, saved for the national application
mf = lgb.LGBMRegressor(**PARAMS).fit(X.loc[X.dom_C, FEATS], X.loc[X.dom_C, "y"])  # final model: union of both domains
(ROOT / "data/Level2/models").mkdir(exist_ok=True)
mf.booster_.save_model(str(ROOT / "data/Level2/models/regional_v3.txt"))
pd.Series(FEATS).to_csv(ROOT / "data/Level2/models/regional_v3_features.csv", index=False, header=False)
imp = pd.Series(mf.booster_.feature_importance("gain"), index=FEATS).sort_values(ascending=False)
print("top features:", (imp / imp.sum()).head(12).round(3).to_dict())

fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
for name, c in (("A natural", "C0"), ("B extended", "C1"), ("C union", "C2")):
    g = sc[sc.model == name]
    for a, col, lab in zip(ax, ["NSE", "NSE_log", "Q95_bias_pct"], ["NSE", "NSE of log Q (low flows)", "Bias of Q95 (%)"]):
        v = np.sort(g[col].clip(-100 if col.endswith("pct") else -1, 300 if col.endswith("pct") else 1).to_numpy())
        a.plot(v, np.linspace(0, 1, len(v)), color=c, label=f"{name} (median {np.median(g[col]):.2f})"); a.set_xlabel(lab); a.set_ylabel("cumulative share of stations")
ax[0].legend(fontsize=8); fig.suptitle("Regional model v3, held-out stations (spatial block CV), 1999-2025"); fig.tight_layout()
fig.savefig(ROOT / "figures/regional_v3_cv.png", dpi=130)
