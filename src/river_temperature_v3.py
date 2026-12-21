"""v3 (E16 = v2 + SGI2016 glaciers + BFE hydropower descriptors); outputs in data/Level2/wt_v3 and models/river_temp_v3*.
River-temperature model v2, production run (replaces river_temperature.py for the dashboard).

Stage 1: LightGBM (wt_v2_experiments.EXP['E10']: air temperature, snow, discharge, catchment descriptors, glacier, upstream-lake temperature;
         regularised, monotone in air temperature). Spatial block CV (8 KMeans blocks, seed 0), trained on 1999-2025, predicts every day of
         every held-out station to the end of 2026 -> column WT_cv. Final model on all stations saved to models/river_temp_v3.txt.
Stage 2: local calibration (wt_v2_calibrate.py) fitted on 1999-2025 residuals of WT_cv -> WT_cal (in-sample up to 2025, out-of-time in 2026).
Honest scores (never fitted on the scored data): regional = spatial CV 1999-2025; calibrated = the strict test of wt_v2_experiments.py
(calibration 1999-2023, scored 2024-2026, other blocks), stored in the columns *_holdout.
Outputs: data/Level2/wt_v2/cv_predictions.csv, scores.csv, models/river_temp_v3*.txt
Run from the project root: python src/wt_v2_table.py && python src/river_temperature_v2.py   (wt_v2_experiments.py test E10 first for the holdout scores)
"""
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wt_v2_experiments as E  # noqa: E402
from wt_v2_calibrate import ar_nowcast, calibrate  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/Level2/wt_v3"; OUT.mkdir(exist_ok=True)
feats, params, mono = E.EXP["E16"]
p = dict(params); p["monotone_constraints"] = [1 if c in E.MONO else 0 for c in feats]
X = E.X; d = X[X.WT.notna()].copy()
st = d.drop_duplicates("station").set_index("station")[["x", "y"]]
blk = pd.Series(KMeans(8, n_init=10, random_state=0).fit_predict(st), index=st.index); d["block"] = d.station.map(blk)
train_ok = d.date <= "2025-12-31"
d["WT_cv"] = np.nan
for b in sorted(d.block.unique()):
    tr, te = train_ok & (d.block != b), d.block == b
    d.loc[te, "WT_cv"] = lgb.LGBMRegressor(**p).fit(d.loc[tr, feats], d.loc[tr, "WT"]).predict(d.loc[te, feats]); print("block", b, flush=True)
m = lgb.LGBMRegressor(**p).fit(d.loc[train_ok, feats], d.loc[train_ok, "WT"])
(ROOT / "data/Level2/models").mkdir(exist_ok=True)
m.booster_.save_model(str(ROOT / "data/Level2/models/river_temp_v3.txt")); pd.Series(feats).to_csv(ROOT / "data/Level2/models/river_temp_v3_features.csv", index=False, header=False)
# stage 2
d["pred"] = d.WT_cv
cal = calibrate(d[["station", "date", "WT", "pred"]], "2025-12-31", 2, True, 10, all_dates=True)
d = d.merge(cal[["station", "date", "cal"]].rename(columns={"cal": "WT_cal"}), on=["station", "date"], how="left")
d[["station", "date", "WT", "WT_cv", "WT_cal"]].to_csv(OUT / "cv_predictions.csv", index=False, float_format="%.3f")
# scores
rm = lambda e: float(np.sqrt(np.mean(np.square(e))))
dd = d[d.date <= "2025-12-31"].dropna(subset=["WT_cv"]); rows = []
for s, g in dd.groupby("station"):
    e = g.WT_cv - g.WT; jja = g.date.dt.month.isin([6, 7, 8]); hot = g.date.dt.year.isin([2003, 2015, 2018, 2022]) & g.date.dt.month.isin([7, 8])
    rows.append(dict(station=s, RMSE=rm(e), bias=e.mean(), NSE=1 - (e ** 2).sum() / ((g.WT - g.WT.mean()) ** 2).sum(), n=len(g), RMSE_JJA=rm(e[jja]) if jja.any() else np.nan,
                     RMSE_hot=rm(e[hot]) if hot.sum() > 20 else np.nan, bias_JJA=e[jja].mean() if jja.any() else np.nan))
sc = pd.DataFrame(rows)
f = OUT / "pred_test_E16.csv"
if f.exists():
    t = pd.read_csv(f, dtype={"station": str}, parse_dates=["date"]); c = calibrate(t, "2023-12-31", 2, True, 10).dropna(subset=["WT", "cal"])
    h = c.groupby("station").apply(lambda g: pd.Series(dict(RMSE_regional_holdout=rm(g.pred - g.WT), RMSE_cal_holdout=rm(g.cal - g.WT), n_holdout=len(g)))).reset_index()
    sc = sc.merge(h, on="station", how="left")
dom = pd.read_csv(ROOT / "data/Level1/station_domain.csv", dtype={"station": str}).set_index("station")[["label", "mean_z", "area_km2"]]
sc = sc.merge(dom, left_on="station", right_index=True, how="left"); sc.to_csv(OUT / "scores.csv", index=False, float_format="%.3f")
print("spatial CV 1999-2025: median station RMSE %.2f, median NSE %.2f; JJA RMSE (all rows) %.2f" % (sc.RMSE.median(), sc.NSE.median(), rm(dd[dd.date.dt.month.isin([6, 7, 8])].WT_cv - dd[dd.date.dt.month.isin([6, 7, 8])].WT)))
if "RMSE_cal_holdout" in sc:
    print("holdout 2024-26: regional median station RMSE %.2f -> calibrated %.2f" % (sc.RMSE_regional_holdout.median(), sc.RMSE_cal_holdout.median()))
