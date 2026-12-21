"""Regional rain-runoff model v4, production run (replaces regional_model_v3.py for the dashboard and the lake balance).

Stage 1: LightGBM on sqrt of specific discharge, features of v3 plus elevation-band snow, ice melt and potential evapotranspiration
         (q_v4_experiments.EXP['V3'], training rows thinned to every third day as validated). Spatial block CV (8 blocks, seed 0), trained on
         1999-2025, predicts every day of every held-out station to the end of 2026. Final model on all domain-C stations: models/regional_v5.txt.
Stage 2: local calibration in log space (q_v4_calibrate.py) fitted on 1999-2025 residuals -> column cal (in-sample to 2025, out-of-time in 2026).
Honest scores: regional = spatial CV on 1999-2025; calibrated = strict test of q_v4_experiments.py (calibration 1999-2023, scored 2024-2026).
Outputs: data/Level2/q_v4/cv_predictions.csv, scores.csv, models/regional_v5.txt, regional_v5_features.csv
Run from the project root: python src/q_v4_table.py && python src/q_v4_experiments.py test V3 && python src/regional_model_v4.py
"""
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q_v4_experiments as E  # noqa: E402
from q_v4_calibrate import calibrate  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/Level2/q_v5"; OUT.mkdir(exist_ok=True)
feats, params = E.EXP["V8"]
d = E.X[E.X.Q.notna()].copy()
st = d.drop_duplicates("station").set_index("station")[["x", "ycoord"]]
blk = pd.Series(KMeans(8, n_init=10, random_state=0).fit_predict(st), index=st.index); d["block"] = d.station.map(blk)
train_ok = (d.date <= "2025-12-31") & (d.date.dt.dayofyear % E.STRIDE == 0)
d["pred"] = np.nan
for b in sorted(d.block.unique()):
    tr, te = train_ok & (d.block != b), d.block == b
    m = lgb.LGBMRegressor(**params).fit(d.loc[tr, feats], d.loc[tr, "y"])
    d.loc[te, "pred"] = np.clip(m.predict(d.loc[te, feats]), 0, None) ** 2 * d.loc[te, "area_km2"] / 86.4; print("block", b, flush=True)
m = lgb.LGBMRegressor(**params).fit(d.loc[train_ok, feats], d.loc[train_ok, "y"])
(ROOT / "data/Level2/models").mkdir(exist_ok=True)
m.booster_.save_model(str(ROOT / "data/Level2/models/regional_v5.txt")); pd.Series(feats).to_csv(ROOT / "data/Level2/models/regional_v5_features.csv", index=False, header=False)
cal = calibrate(d[["station", "date", "Q", "pred"]], "2025-12-31", 2, True, 10, all_dates=True, cal=True)
d = d.merge(cal[["station", "date", "cal"]], on=["station", "date"], how="left")
d[["station", "date", "Q", "pred", "cal"]].to_csv(OUT / "cv_predictions.csv", index=False, float_format="%.3f")
dd = d[d.date <= "2025-12-31"].copy(); s = E.scores(dd.rename(columns={}))
dom = pd.read_csv(ROOT / "data/Level1/station_domain.csv", dtype={"station": str}).set_index("station")[["label", "area_km2"]]
s = s.merge(dom, left_on="station", right_index=True, how="left")
f = OUT / "pred_test_V8.csv"
if f.exists():
    t = pd.read_csv(f, dtype={"station": str}, parse_dates=["date"]); c = calibrate(t, "2023-12-31", 2, True, 10, cal=True)
    h = E.scores(c.dropna(subset=["Q", "cal"]).assign(pred=lambda x: x.cal)).set_index("station")[["nse", "nse_log", "kge", "vol_bias"]].add_suffix("_cal_holdout")
    h2 = E.scores(c.dropna(subset=["Q", "pred"])).set_index("station")[["nse", "nse_log", "kge", "vol_bias"]].add_suffix("_reg_holdout")
    s = s.merge(h, left_on="station", right_index=True, how="left").merge(h2, left_on="station", right_index=True, how="left")
s.to_csv(OUT / "scores.csv", index=False, float_format="%.3f")
print("spatial CV 1999-2025 medians:", s[["nse", "nse_log", "kge"]].median().round(2).to_dict(), "|vol bias|", round(s.vol_bias.abs().median(), 1))
if "nse_cal_holdout" in s:
    print("holdout 2024-26 medians: regional", s[["nse_reg_holdout", "nse_log_reg_holdout"]].median().round(2).to_dict(), "calibrated", s[["nse_cal_holdout", "nse_log_cal_holdout"]].median().round(2).to_dict())
