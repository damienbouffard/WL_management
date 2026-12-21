"""Experiments for the river-temperature model v2 under a strict, overfitting-safe protocol.

DEV  : spatial-block CV (8 KMeans blocks, seed 0), training and evaluation on 1999-2023 only. All design choices are made here.
TEST : opened once, at the end, with a DIFFERENT block partition (6 blocks, seed 7): models trained on 1999-2023 at the stations outside
       the held-out block are scored at the held-out stations on 2024-2026, so both stations and years are unseen.
Run from the project root: python src/wt_v2_experiments.py dev E0 E1 ...   |   python src/wt_v2_experiments.py test E0 E5
"""
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
X = pd.read_pickle(ROOT / "data/Level2/wt_v2/table.pkl")
from calendar_features import calendar_frame  # noqa: E402
_c = calendar_frame(X.date.to_numpy()); X["sat"] = _c.sat.to_numpy(); X["sunhol"] = _c.sunhol.to_numpy(); X["bridge"] = _c.bridge.to_numpy(); X["dow"] = X.date.dt.dayofweek.to_numpy()
BASE = ["T0", "Tmean3", "Tmean7", "Tmean14", "Tmean30", "Tmean90", "swe", "melt", "Wsum7", "Wsum30", "doy_sin", "doy_cos",
        "mean_z", "area_km2", "CLC_Wasserflaechen", "mean_s"] + ["x_300", "x300_600", "x600_900", "x900_1200", "x1200_1500", "x1500_2000", "x2000_2500", "x2500_3000", "x3000_"]
Q = ["q_mm", "q_mm_roll7", "qrel30", "qrel90"]
STAT = ["glac_frac", "hp_ratio", "karst_perc"]
LAKE = ["lake_share", "T_lake", "T_lake3", "T_lake_anom"]
GLAC = ["glac_melt7", "glac_melt30"]
P0 = dict(n_estimators=500, learning_rate=0.05, num_leaves=63, min_child_samples=100, subsample=0.7, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, n_jobs=-1, verbose=-1)
P1 = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=400, subsample=0.7, subsample_freq=1, colsample_bytree=0.7, reg_lambda=20.0, n_jobs=-1, verbose=-1)
QS = ["qs_mm", "qs_roll7", "qsrel30", "qsrel90"]
CALF = ["sat", "sunhol", "bridge", "dow"]
HPN = ["hpn_q", "hpn_qs", "hpn_res"]
GLACS = ["gs", "gs_z", "gm7s", "gm30s"]
GLACP = ["glac_p", "gm7", "gm30"]
EXTRA = ["min_z", "max_z", "AS_Siedlungsflaechen", "AS_Landwirtschaftsflaechen", "AS_bestockteFlaechen", "AS_unproduktiveFlaechen", "rain_mean_annual_mm"]
MONO = ["T0", "Tmean3", "Tmean7", "Tmean14", "Tmean30", "Tmean90"]
EXP = {
    "E0": (BASE, P0, False),                       # v1 no-Q variant
    "E1": (BASE + STAT, P0, False),
    "E2": (BASE + STAT + LAKE, P0, False),
    "E3": (BASE + STAT + LAKE + GLAC, P0, False),
    "E4": (BASE + STAT + LAKE + GLAC + Q, P0, False),
    "E5": (BASE + STAT + LAKE + GLAC, P1, False),  # more regularised
    "E6": (BASE + STAT + LAKE + GLAC, P1, True),   # regularised + monotone in air temperature
    "E7": (BASE + STAT + LAKE + GLAC + Q, P1, True),
    "E8": (BASE + STAT + LAKE + GLAC + EXTRA, P0, False),
    "E9": (BASE + STAT + LAKE + GLAC + EXTRA + Q, P0, False),
    "E10": (BASE + STAT + LAKE + GLAC + EXTRA + Q, P1, True),
    # nationally applicable variants (no glacier inventory, hydropower or karst descriptors; discharge = simulated natural flow)
    "E12": (BASE + GLACP + LAKE + EXTRA, P1, True),
    "E13": (BASE + GLACP + LAKE + EXTRA + QS, P1, True),
    "E14": (BASE + GLACP + LAKE + EXTRA + HPN, P1, True),
    "E15": (BASE + GLACS + LAKE + EXTRA + HPN, P1, True),
    "E16": (BASE + STAT + LAKE + GLAC + EXTRA + Q + GLACS + HPN, P1, True),
    "E17": (BASE + STAT + LAKE + GLAC + EXTRA + Q + GLACS + HPN + CALF, P1, True),
    "E11": (BASE + STAT + ["res_ratio"] + LAKE + GLAC + EXTRA + Q, P1, True),
}


def run(feats, params, mono, mode):
    d = X[X.WT.notna()].copy()
    st = d.drop_duplicates("station").set_index("station")[["x", "y"]]
    k, seed = (8, 0) if mode == "dev" else (6, 7)
    blk = pd.Series(KMeans(k, n_init=10, random_state=seed).fit_predict(st), index=st.index); d["block"] = d.station.map(blk)
    train_ok = d.date <= "2023-12-31"; eval_ok = train_ok if mode == "dev" else d.date.notna()   # test: all years predicted, scored from 2024 only
    p = dict(params)
    if mono:
        p["monotone_constraints"] = [1 if c in MONO else 0 for c in feats]
    d["pred"] = np.nan
    for b in sorted(d.block.unique()):
        tr, te = train_ok & (d.block != b), eval_ok & (d.block == b)
        d.loc[te, "pred"] = lgb.LGBMRegressor(**p).fit(d.loc[tr, feats], d.loc[tr, "WT"]).predict(d.loc[te, feats])
    return d[d.pred.notna()]


def report(d, name):
    d = d.copy(); d["e"] = d.pred - d.WT; m = d.date.dt.month
    rm = lambda g: float(np.sqrt((g.e ** 2).mean()))
    per = d.groupby("station").apply(rm)
    hot = d[d.date.dt.year.isin([2003, 2015, 2018, 2022]) & m.isin([7, 8])]
    out = dict(exp=name, rmse=rm(d), rmse_station_median=per.median(), rmse_JJA=rm(d[m.isin([6, 7, 8])]), bias_JJA=d[m.isin([6, 7, 8])].e.mean(),
               rmse_hot=rm(hot) if len(hot) else np.nan, bias_hot=hot.e.mean() if len(hot) else np.nan)
    gl = d[d.glac_frac > 0.1]; out["glac_rmse_JA"] = rm(gl[gl.date.dt.month.isin([7, 8])]) if len(gl) else np.nan; out["glac_bias_JA"] = gl[gl.date.dt.month.isin([7, 8])].e.mean() if len(gl) else np.nan
    lk = d[d.lake_share > 0.3]; out["lake_rmse"] = rm(lk) if len(lk) else np.nan
    s = d[(d.station == "2009")]; out["scex_rmse_JA"] = rm(s[s.date.dt.month.isin([7, 8])]) if len(s) else np.nan; out["scex_bias_JA"] = s[s.date.dt.month.isin([7, 8])].e.mean() if len(s) else np.nan
    out["n_stations"] = d.station.nunique(); out["n"] = len(d)
    return out


if __name__ == "__main__":
    mode = sys.argv[1]; names = sys.argv[2:]
    f = ROOT / f"data/Level2/wt_v2/results_{mode}.csv"
    res = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["exp"])
    for n in names:
        feats, params, mono = EXP[n]
        d = run(feats, params, mono, mode); r = report(d if mode == "dev" else d[d.date >= "2024-01-01"], n)
        res = pd.concat([res[res.exp != n], pd.DataFrame([r])]); res.to_csv(f, index=False, float_format="%.3f")
        d[["station", "date", "WT", "pred"]].to_csv(ROOT / f"data/Level2/wt_v2/pred_{mode}_{n}.csv", index=False, float_format="%.3f")
        print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
