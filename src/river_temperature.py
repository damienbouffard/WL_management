"""Regional model of daily river water temperature (WT) from air temperature, discharge, snow and catchment descriptors.

Training: BAFU daily mean water temperature (data/Level0/bafu/daily_wt) at stations with a 'good' catchment link, 1999-2025.
Features: catchment-mean air temperature (TabsD) now and averaged over 3-90 days, discharge now and relative to its 30/90-day mean
(observed for training; modelled 'natural' discharge when applied nationally), snow melt and snow store, day of year, mean altitude,
area, share of lake area in the catchment (lakes warm the outflow), hypsometric bands (glacier-fed rivers stay cold).
Validation: spatial block cross-validation (held-out stations), plus the three hottest summers.
Outputs: data/Level2/river_temperature_cv_scores.csv, river_temperature_cv_predictions.csv, models/river_temp_v1.txt, figures/river_temperature_cv.png
Run from the project root: python src/river_temperature.py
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
from water_balance import read_station

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
dom = pd.read_csv(ROOT / "data/Level1/station_domain.csv", dtype={"station": str})
ez = pd.read_csv(ROOT / "data/Level1/catchments/ezg_all_static.csv")
BANDS = ["x_300", "x300_600", "x600_900", "x900_1200", "x1200_1500", "x1500_2000", "x2000_2500", "x2500_3000", "x3000_"]
dom = dom.drop(columns=[c for c in ("CLC_Wasserflaechen",) if c in dom]).merge(ez[["EZGNR", "CLC_Wasserflaechen"]], on="EZGNR", how="left")
st = dom[(dom.link_quality == "good") & dom.area_ok & (dom.area_km2 >= 5)].copy()
rain = pd.read_csv(ROOT / "data/Level2/catchment_rain_daily.csv", index_col=0, parse_dates=True)
T = pd.read_csv(ROOT / "data/Level2/catchment_tabs_daily.csv", index_col=0, parse_dates=True)
SN = pd.read_csv(ROOT / "data/Level2/catchment_snow_daily.csv", dtype={"station": str}, parse_dates=["date"])
SN = {k: g.set_index("date") for k, g in SN.groupby("station")}
STATIC = ["mean_z", "area_km2", "CLC_Wasserflaechen", "mean_s"] + BANDS


def read_wt(no):
    f = ROOT / f"data/Level0/bafu/daily_wt/{no}_wt.csv"
    if not f.exists() or f.stat().st_size < 90:
        return None
    df = pd.read_csv(f, parse_dates=["timestamp_utc"])
    df = df[df.parameter == "WT"]
    idx = df.timestamp_utc.dt.tz_convert("Europe/Zurich").dt.tz_localize(None).dt.floor("D")
    s = pd.Series(df.value.to_numpy(), index=idx)
    return s[~s.index.duplicated()].loc["1999":"2026"]   # 2026 rows are predicted but never used for training or scoring


frames = []
for r in st.itertuples():
    wt = read_wt(r.station)
    if wt is None or wt.notna().sum() < 730:
        continue
    try:
        q = read_station(r.station, "Q")
    except FileNotFoundError:
        continue
    f = all_features(rain[r.station], T[r.station], SN[r.station])
    f["Q"] = q.reindex(f.index); f["q_mm"] = f.Q * 86.4 / r.area_km2
    for n in (30, 90):
        f[f"qrel{n}"] = f.q_mm / f.q_mm.rolling(n, min_periods=n // 2).mean()
    f["q_mm_roll7"] = f.q_mm.rolling(7, min_periods=4).mean()
    for n in (14,):
        f[f"Tmean{n}"] = T[r.station].rolling(n, min_periods=n).mean()
    f["WT"] = wt.reindex(f.index); f["station"] = r.station
    for c in STATIC:
        f[c] = getattr(r, c)
    f["x"], f["y"] = r.x, r.y
    frames.append(f.reset_index(names="date"))
X = pd.concat(frames).dropna(subset=["WT", "Tmean90", "q_mm"])
X = X[(X.WT > -0.5) & (X.WT < 32)]   # sensor errors (negative values below -0.5 C are not physical for flowing water)
FE = ["T0", "Tmean3", "Tmean7", "Tmean14", "Tmean30", "Tmean90", "swe", "melt", "Wsum7", "Wsum30", "doy_sin", "doy_cos", "q_mm", "q_mm_roll7", "qrel30", "qrel90"] + STATIC
import os
if os.environ.get("NOQ"):
    FE = [c for c in FE if not c.startswith("q")]; TAG = "_noq"
else:
    TAG = ""
print(len(X), "station-days;", X.station.nunique(), "stations with water temperature", flush=True)
loc = X.drop_duplicates("station").set_index("station")[["x", "y"]]
k = 8 if len(loc) >= 24 else max(2, len(loc) // 4)
blk = pd.Series(KMeans(k, n_init=10, random_state=0).fit_predict(loc), index=loc.index); X["block"] = X.station.map(blk)
PARAMS = dict(n_estimators=500, learning_rate=0.05, num_leaves=63, min_child_samples=100, subsample=0.7, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, n_jobs=-1, verbose=-1)
X["WT_cv"] = np.nan
for b in sorted(X.block.unique()):
    tr, te = (X.block != b) & (X.date <= "2025-12-31"), X.block == b
    X.loc[te, "WT_cv"] = lgb.LGBMRegressor(**PARAMS).fit(X.loc[tr, FE], X.loc[tr, "WT"]).predict(X.loc[te, FE])
    print("block", b, flush=True)
X_all = X; X = X[X.date <= "2025-12-31"].copy()   # scores, final model and figures use 1999-2025 only
X["err"] = X.WT_cv - X.WT


def sc(g):
    return pd.Series({"RMSE": np.sqrt((g.err ** 2).mean()), "bias": g.err.mean(), "NSE": 1 - (g.err ** 2).sum() / ((g.WT - g.WT.mean()) ** 2).sum(), "n": len(g)})


per = X.groupby("station").apply(sc).join(dom.set_index("station")[["label", "mean_z", "area_km2"]])
per.to_csv(ROOT / f"data/Level2/river_temperature_cv_scores{TAG}.csv", float_format="%.3f")
X_all[["station", "date", "WT", "WT_cv"]].to_csv(ROOT / f"data/Level2/river_temperature_cv_predictions{TAG}.csv", index=False, float_format="%.3f")
print("held-out stations: median RMSE %.2f C, median bias %.2f C, median NSE %.2f" % (per.RMSE.median(), per.bias.median(), per.NSE.median()))
hot = X[X.date.dt.year.isin([2003, 2018, 2022]) & X.date.dt.month.isin([7, 8])]
print("July-August 2003/2018/2022: RMSE %.2f, bias %.2f C" % (np.sqrt((hot.err ** 2).mean()), hot.err.mean()))
print("by altitude:", per.groupby(pd.cut(per.mean_z, [0, 800, 1500, 4000]))[["RMSE", "NSE"]].median().round(2).to_dict())
m = lgb.LGBMRegressor(**PARAMS).fit(X[FE], X.WT)
(ROOT / "data/Level2/models").mkdir(exist_ok=True)
m.booster_.save_model(str(ROOT / f"data/Level2/models/river_temp_v1{TAG}.txt")); pd.Series(FE).to_csv(ROOT / f"data/Level2/models/river_temp_v1{TAG}_features.csv", index=False, header=False)
imp = pd.Series(m.booster_.feature_importance("gain"), index=FE).sort_values(ascending=False); print("top features:", (imp / imp.sum()).head(8).round(3).to_dict())
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
ax[0].hexbin(X.WT, X.WT_cv, gridsize=60, bins="log", cmap="viridis"); ax[0].plot([0, 28], [0, 28], "k", lw=0.7); ax[0].set_xlabel("Observed water temperature (°C)"); ax[0].set_ylabel("Predicted, held-out stations (°C)")
ax[1].hist(per.RMSE, bins=20); ax[1].set_xlabel("RMSE per held-out station (°C)"); ax[1].set_ylabel("stations")
fig.suptitle("River temperature model, spatial block cross-validation"); fig.tight_layout(); fig.savefig(ROOT / f"figures/river_temperature_cv{TAG}.png", dpi=130)
