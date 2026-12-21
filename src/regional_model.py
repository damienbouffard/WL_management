"""First regional rain-runoff model: LightGBM predicting specific discharge from catchment rain and static descriptors.

Trained on gauged Swiss catchments (2014-2025), evaluated on stations that are NOT in the training folds
(spatial block cross-validation: stations are clustered by location, whole clusters are held out). This mimics
prediction for an ungauged river. A no-rain baseline (static descriptors + day of year) shows what rain adds.

Domain: 'good' station-catchment link, area >= 10 km2, runoff ratio 0.3-1.2 (excludes glacier-fed and hydropower or karst
catchments, to be handled later with a glacier fraction and a regulation flag).
Version 2 adds daily air temperature (TabsD) and a lumped degree-day snow model (catchment_temp.py): temperature means, snow store,
melt and liquid water input (rain + melt) with their antecedent sums. A strict test trains on 2014-2021 only and predicts the held-out
blocks in 2022-2025 (new places and new years). Version 1 results (rain + static only) are the "rain + static" model.

Run from the project root: python src/regional_model.py
"""
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
st = pd.read_csv(ROOT / "data/Level2/regional_stations.csv", dtype={"station": str})
rain = pd.read_csv(ROOT / "data/Level2/catchment_rain_daily.csv", index_col=0, parse_dates=True)
tab = pd.read_csv(ROOT / "data/Level2/regional_table.csv", dtype={"station": str}, parse_dates=["date"])

dom = st[(st.link_quality == "good") & (st.area_km2 >= 10) & st.runoff_ratio.between(0.3, 1.2)].copy()
print(len(dom), "stations in the training domain (of", len(st), ")")

STATIC = ["area_km2", "mean_z", "mean_s", "min_z", "max_z", "AS_Siedlungsflaechen", "AS_Landwirtschaftsflaechen",
          "AS_bestockteFlaechen", "AS_unproduktiveFlaechen", "rain_mean_annual_mm"]


def rain_features(p):
    f = pd.DataFrame(index=p.index)
    f["P0"] = p
    f["P1"] = p.shift(1)
    f["P2"] = p.shift(2)
    for n in (3, 7, 14, 30, 60, 90):
        f[f"Psum{n}"] = p.rolling(n, min_periods=n).sum()
    for k in (0.8, 0.9, 0.97):  # antecedent precipitation index
        f[f"API{k}"] = p.ewm(alpha=1 - k, adjust=False).mean()
    return f


T = pd.read_csv(ROOT / "data/Level2/catchment_tabs_daily.csv", index_col=0, parse_dates=True)
SN = pd.read_csv(ROOT / "data/Level2/catchment_snow_daily.csv", dtype={"station": str}, parse_dates=["date"])
SN = {k: g.set_index("date") for k, g in SN.groupby("station")}


def temp_features(t, sn):
    f = pd.DataFrame(index=t.index)
    f["T0"] = t
    for n in (3, 7, 30, 90):
        f[f"Tmean{n}"] = t.rolling(n, min_periods=n).mean()
    f["swe"] = sn["swe_mm"]
    f["melt"] = sn["melt_mm"]
    w = sn["water_input_mm"]
    f["W0"] = w
    for n in (3, 7, 14, 30, 60):
        f[f"Wsum{n}"] = w.rolling(n, min_periods=n).sum()
    for k in (0.9, 0.97):
        f[f"WAPI{k}"] = w.ewm(alpha=1 - k, adjust=False).mean()
    return f


frames = []
for s in dom.station:
    f = rain_features(rain[s])
    f["doy_sin"] = np.sin(2 * np.pi * f.index.dayofyear / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * f.index.dayofyear / 365.25)
    f = f.join(temp_features(T[s], SN[s]))
    f["station"] = s
    f.index.name = "date"
    frames.append(f.reset_index())
X = pd.concat(frames).merge(tab, on=["station", "date"], how="inner").merge(dom[["station", "x", "y"] + STATIC], on="station")
X = X.dropna(subset=["Psum90"])
X["q_mm"] = X["Q"] * 86.4 / X["area_km2"]          # specific discharge, mm/day
X["y"] = np.sqrt(X["q_mm"])
RAIN = [c for c in X.columns if c.startswith(("P", "API"))] + ["doy_sin", "doy_cos"]
RAIN = [c for c in RAIN if c not in ("Q",)]
TEMP = [c for c in X.columns if c.startswith(("T0", "Tmean", "swe", "melt", "W0", "Wsum", "WAPI"))]
FEATS = {"model (rain + static)": RAIN + STATIC, "model v2 (+ temperature, snow)": RAIN + TEMP + STATIC,
         "baseline (no rain)": ["doy_sin", "doy_cos"] + STATIC}
V2 = "model v2 (+ temperature, snow)"
print(len(X), "rows,", X.station.nunique(), "stations")

# spatial blocks
loc = dom.set_index("station")[["x", "y"]]
blk = pd.Series(KMeans(8, n_init=10, random_state=0).fit_predict(loc), index=loc.index)
X["block"] = X["station"].map(blk)
PARAMS = dict(n_estimators=500, learning_rate=0.05, num_leaves=63, min_child_samples=300, subsample=0.7, subsample_freq=1,
              colsample_bytree=0.8, reg_lambda=5.0, n_jobs=-1, verbose=-1)

pred = {k: pd.Series(np.nan, index=X.index) for k in list(FEATS) + ["v2 strict (train 2014-2021)"]}
imp = None
for b in sorted(X.block.unique()):
    tr, te = X.block != b, X.block == b
    for name, cols in FEATS.items():
        m = lgb.LGBMRegressor(**PARAMS).fit(X.loc[tr, cols], X.loc[tr, "y"])
        pred[name][te] = np.clip(m.predict(X.loc[te, cols]), 0, None) ** 2
        if name == V2 and imp is None:
            imp = pd.Series(m.booster_.feature_importance("gain"), index=cols)
    # strict: new places and new years
    tr2, te2 = tr & (X.date < "2022-01-01"), te & (X.date >= "2022-01-01")
    m = lgb.LGBMRegressor(**PARAMS).fit(X.loc[tr2, FEATS[V2]], X.loc[tr2, "y"])
    pred["v2 strict (train 2014-2021)"][te2] = np.clip(m.predict(X.loc[te2, FEATS[V2]]), 0, None) ** 2
    print("block", b, "held out:", int(X[te].station.nunique()), "stations", flush=True)


def scores(df, obs, sim):
    o, s = df[obs].to_numpy(), df[sim].to_numpy()
    nse = 1 - ((o - s) ** 2).sum() / ((o - o.mean()) ** 2).sum()
    r = np.corrcoef(o, s)[0, 1]
    kge = 1 - np.sqrt((r - 1) ** 2 + (s.std() / o.std() - 1) ** 2 + (s.mean() / o.mean() - 1) ** 2)
    return nse, kge, 100 * (s.sum() / o.sum() - 1)


rows = []
late = X.date >= "2022-01-01"
for name in pred:
    X["Qsim"] = pred[name] * X["area_km2"] / 86.4
    X[f"Q_{name}"] = X["Qsim"]
    for period, sel in (("2014-2025", pd.Series(True, index=X.index)), ("2022-2025", late)):
        if name.startswith("v2 strict") and period == "2014-2025":
            continue
        for s_, g in X[sel & X["Qsim"].notna()].groupby("station"):
            nse, kge, bias = scores(g, "Q", "Qsim")
            rows.append((name, period, s_, nse, kge, bias))
sc = pd.DataFrame(rows, columns=["model", "period", "station", "NSE", "KGE", "bias_pct"]).merge(dom[["station", "label", "area_km2", "mean_z"]], on="station")
sc.to_csv(ROOT / "data/Level2/regional_cv_scores.csv", index=False, float_format="%.3f")
X[["station", "date", "Q"] + [f"Q_{k}" for k in pred]].to_csv(ROOT / "data/Level2/regional_cv_predictions.csv", index=False, float_format="%.3f")
print("\nMedian (quartiles) of per-station scores on held-out stations:")
for (mod, per), g in sc.groupby(["model", "period"]):
    q = g[["NSE", "KGE", "bias_pct"]].quantile([.25, .5, .75])
    print(f"{mod:34s} {per}  NSE {q.NSE[.5]:.2f} ({q.NSE[.25]:.2f}-{q.NSE[.75]:.2f})  KGE {q.KGE[.5]:.2f}  bias {q.bias_pct[.5]:+.1f} %  NSE>0.5: {(g.NSE>0.5).mean():.0%}")
sc["alt"] = pd.cut(sc["mean_z"], [0, 800, 1500, 4000], labels=["< 800 m", "800-1500 m", "> 1500 m"])
print("\nMedian NSE by mean catchment altitude (2014-2025, spatial hold-out):")
print(sc[sc.period == "2014-2025"].pivot_table(index="alt", columns="model", values="NSE", aggfunc="median").round(2).to_string())
print("\nfeature importance v2 (gain, top 12, last fold):\n", (imp / imp.sum()).sort_values(ascending=False).head(12).round(3))

L = {"2486": "Veveyse", "2203": "Grande Eau", "2432": "Venoge", "2433": "Aubonne", "2493": "Promenthouse"}
print("\nLéman tributaries (held out, 2014-2025), NSE rain+static -> v2:")
tt = sc[(sc.station.isin(L)) & (sc.period == "2014-2025")].pivot_table(index="label", columns="model", values="NSE")
print(tt[["model (rain + static)", V2]].round(2).to_string())
for mod in ("model (rain + static)", V2):
    sub = X[X.station.isin(L)].groupby("date")[["Q", f"Q_{mod}"]].sum()
    n_ = 1 - ((sub.iloc[:, 0] - sub.iloc[:, 1]) ** 2).sum() / ((sub.iloc[:, 0] - sub.iloc[:, 0].mean()) ** 2).sum()
    print(f"Sum of the gauged tributaries in the domain, {mod}: NSE {n_:.2f}, bias {100*(sub.iloc[:,1].sum()/sub.iloc[:,0].sum()-1):+.1f} %")

# figure
M2 = "model (rain + static)"
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
for name, c in zip([ "baseline (no rain)", M2, V2], ["C7", "C1", "C0"]):
    v = np.sort(sc[(sc.model == name) & (sc.period == "2014-2025")]["NSE"].clip(-1)); ax[0].plot(v, np.arange(1, len(v) + 1) / len(v), c, label=name)
v = np.sort(sc[sc.model.str.startswith("v2 strict")]["NSE"].clip(-1)); ax[0].plot(v, np.arange(1, len(v) + 1) / len(v), "C0--", label="v2 strict: new places and new years (2022-2025)")
ax[0].axvline(0.5, color="grey", ls=":"); ax[0].set_xlabel("NSE (daily, held-out stations; clipped at -1)"); ax[0].set_ylabel("Cumulative fraction of stations"); ax[0].legend(fontsize=7)
al = sc[sc.period == "2014-2025"].pivot_table(index="alt", columns="model", values="NSE", aggfunc="median")[["baseline (no rain)", M2, V2]]
al.plot.bar(ax=ax[1], color=["C7", "C1", "C0"], rot=0); ax[1].set_ylabel("Median NSE"); ax[1].set_xlabel("Mean catchment altitude"); ax[1].legend(fontsize=7)
d = X[(X.station == "2203") & (X.date >= "2021-03-01") & (X.date <= "2021-09-30")]
ax[2].plot(d.date, d["Q"], "k", lw=1, label="Grande Eau observed"); ax[2].plot(d.date, d[f"Q_{M2}"], lw=0.9, label="rain + static")
ax[2].plot(d.date, d[f"Q_{V2}"], lw=0.9, label="v2 (+ temperature, snow)"); ax[2].legend(fontsize=8); ax[2].set_ylabel("Q (m$^3$ s$^{-1}$)"); ax[2].tick_params(axis="x", rotation=30)
fig.tight_layout(); fig.savefig(ROOT / "figures/regional_model_cv.png", dpi=150)
