"""Experiments for the regional rain-runoff model v4 under the same overfitting-safe protocol as wt_v2_experiments.py.

DEV : spatial-block CV (8 KMeans blocks, seed 0) on 1999-2023 (training and scoring). All design choices are made here.
TEST: opened once, 6 blocks (seed 7), models trained on 1999-2023 at the stations outside the block, scored at the held-out stations on 2024-2026.
Training rows are thinned (every STRIDE-th day) in the experiments: consecutive days are strongly autocorrelated, so this loses little.
Run: python src/q_v4_experiments.py dev V0 V1 ...   |   python src/q_v4_experiments.py test V0 V4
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
X = pd.read_pickle(ROOT / "data/Level2/q_v4/table.pkl")


def add_new_descriptors(X):
    """Hydropower (BFE), glaciers (SGI2016) and calendar columns, merged on the catchment id and the date."""
    from calendar_features import calendar_frame
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    stt = pd.read_csv(ROOT / "data/Level1/station_static.csv", dtype={"station": str}).drop_duplicates("station").set_index("station")
    e = X.station.map(stt.EZGNR).astype(int); hp = pd.read_csv(ROOT / "data/Level1/catchments/hydropower_features.csv").set_index("EZGNR")
    gl = pd.read_csv(ROOT / "data/Level1/catchments/glacier_features.csv").set_index("EZGNR")
    X["hpn_q"] = e.map(hp.hp_qturb_m3s).fillna(0).to_numpy() * 86.4 / X.area_km2; X["hpn_qs"] = e.map(hp.hp_storage_qturb_m3s).fillna(0).to_numpy() * 86.4 / X.area_km2
    X["hpn_res"] = e.map(hp.res_vol_Mm3).fillna(0).to_numpy() * 1e3 / X.area_km2
    X["gs"] = e.map(gl.glac_frac).fillna(0).to_numpy(); X["gs_z"] = e.map(gl.glac_z_mean).fillna(X.mean_z).to_numpy()
    dz = 0.0065 * (X.gs_z - X.mean_z)
    X["gm7s"] = X.gs * np.maximum(X.Tmean7 - dz, 0); X["gm30s"] = X.gs * np.maximum(X.Tmean30 - dz, 0)
    c = calendar_frame(X.date.to_numpy()); X["sat"] = c.sat.to_numpy(); X["sunhol"] = c.sunhol.to_numpy(); X["bridge"] = c.bridge.to_numpy(); X["dow"] = X.date.dt.dayofweek.to_numpy()
    return X


X = add_new_descriptors(X)
BANDS = ["x_300", "x300_600", "x600_900", "x900_1200", "x1200_1500", "x1500_2000", "x2000_2500", "x2500_3000", "x3000_"]
STATIC = ["area_km2", "mean_z", "mean_s", "min_z", "max_z", "AS_Siedlungsflaechen", "AS_Landwirtschaftsflaechen", "AS_bestockteFlaechen", "AS_unproduktiveFlaechen", "rain_mean_annual_mm"] + BANDS
LONG = ["bWsum180", "bWsum365", "Psum180", "Psum365", "petsum180", "petsum365", "pme180", "pme365"]
DYN3 = [c for c in X.columns if c.startswith(("P", "API", "T0", "Tmean", "swe", "melt", "W0", "Wsum", "WAPI", "doy")) and c not in ["Q"] + LONG]
PET = ["pet", "petsum30", "petsum90", "pme30", "pme90"]
BSNOW = ["bW0", "bswe", "bWsum3", "bWsum7", "bWsum14", "bWsum30", "bWsum60", "bmelt7", "bmelt30", "bWAPI97"]
ICE = ["ice7", "ice30"]
P0 = dict(n_estimators=500, learning_rate=0.05, num_leaves=63, min_child_samples=300, subsample=0.7, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, n_jobs=-1, verbose=-1)
P1 = dict(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=800, subsample=0.7, subsample_freq=1, colsample_bytree=0.6, reg_lambda=30.0, n_jobs=-1, verbose=-1)
EXP = {"V0": (DYN3 + STATIC, P0), "V1": (DYN3 + STATIC + PET, P0), "V2": (DYN3 + STATIC + PET + BSNOW, P0), "V3": (DYN3 + STATIC + PET + BSNOW + ICE, P0),
       "V4": (DYN3 + STATIC + PET + BSNOW + ICE, P1), "V5": (STATIC + PET + BSNOW + ICE + [c for c in DYN3 if c.startswith(("P", "API", "Tmean", "doy"))], P1)}
EXP["V6"] = (DYN3 + STATIC + PET + BSNOW + ICE + LONG, P0)
HPN = ["hpn_q", "hpn_qs", "hpn_res"]; GS = ["gs", "gs_z", "gm7s", "gm30s"]; CAL = ["sat", "sunhol", "bridge", "dow"]
EXP["V7"] = (DYN3 + STATIC + PET + BSNOW + ICE + HPN + GS, P0)
EXP["V8"] = (DYN3 + STATIC + PET + BSNOW + ICE + HPN + GS + CAL, P0)
EXP["V9"] = (DYN3 + STATIC + PET + BSNOW + ICE + GS, P0)
STRIDE = 3


def run(feats, params, mode):
    d = X[X.Q.notna()].copy()
    st = d.drop_duplicates("station").set_index("station")[["x", "ycoord"]]
    k, seed = (8, 0) if mode == "dev" else (6, 7)
    blk = pd.Series(KMeans(k, n_init=10, random_state=seed).fit_predict(st), index=st.index); d["block"] = d.station.map(blk)
    train_ok = (d.date <= "2023-12-31") & (d.date.dt.dayofyear % STRIDE == 0); eval_ok = (d.date <= "2023-12-31") if mode == "dev" else d.date.notna()
    d["pred"] = np.nan
    for b in sorted(d.block.unique()):
        tr, te = train_ok & (d.block != b), eval_ok & (d.block == b)
        m = lgb.LGBMRegressor(**params).fit(d.loc[tr, feats], d.loc[tr, "y"])
        d.loc[te, "pred"] = np.clip(m.predict(d.loc[te, feats]), 0, None) ** 2 * d.loc[te, "area_km2"] / 86.4
    return d[d.pred.notna()]


def scores(d):
    rows = []
    for s, g in d.groupby("station"):
        o, m = g.Q.to_numpy(), g.pred.to_numpy()
        if len(o) < 365:
            continue
        nse = 1 - ((o - m) ** 2).sum() / ((o - o.mean()) ** 2).sum(); e = 1e-2 * o.mean(); lo, lm = np.log(o + e), np.log(m + e)
        nl = 1 - ((lo - lm) ** 2).sum() / ((lo - lo.mean()) ** 2).sum(); r = np.corrcoef(o, m)[0, 1]
        kge = 1 - np.sqrt((r - 1) ** 2 + (m.std() / o.std() - 1) ** 2 + (m.mean() / o.mean() - 1) ** 2)
        ym = g.groupby(g.date.dt.year).agg(o=("Q", "max"), m=("pred", "max"))
        rows.append(dict(station=s, nse=nse, nse_log=nl, kge=kge, vol_bias=100 * (m.sum() / o.sum() - 1), q95_bias=100 * (np.quantile(m, .05) / np.quantile(o, .05) - 1),
                         max_bias=100 * (ym.m.mean() / ym.o.mean() - 1), glac=g.glac_frac.iloc[0] if "glac_frac" in g else np.nan, z=g.mean_z.iloc[0] if "mean_z" in g else np.nan))
    return pd.DataFrame(rows)


def report(d, name):
    s = scores(d); gl = s.glac > 0.05; hi = (s.z > 1500) & ~gl; lo = s.z <= 1500
    out = dict(exp=name, n=len(s), nse=s.nse.median(), nse_log=s.nse_log.median(), kge=s.kge.median(), vol_bias_abs=s.vol_bias.abs().median(), q95_bias_abs=s.q95_bias.abs().median(), max_bias_abs=s.max_bias.abs().median(),
               nse_pooled_low=s[lo].nse.median(), nse_alpine=s[hi].nse.median(), nse_glacier=s[gl].nse.median(), nlog_glacier=s[gl].nse_log.median(), nse_q25=s.nse.quantile(.25), share_nse_gt_0_5=(s.nse > .5).mean())
    return out


if __name__ == "__main__":
    mode = sys.argv[1]; names = sys.argv[2:]
    f = ROOT / f"data/Level2/q_v4/results_{mode}.csv"
    res = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["exp"])
    for n in names:
        feats, params = EXP[n]
        d = run(feats, params, mode)
        r = report(d if mode == "dev" else d[d.date >= "2024-01-01"], n); res = pd.concat([res[res.exp != n], pd.DataFrame([r])]); res.to_csv(f, index=False, float_format="%.3f")
        d[["station", "date", "Q", "pred"]].to_csv(ROOT / f"data/Level2/q_v4/pred_{mode}_{n}.csv", index=False, float_format="%.3f")
        print({k: (round(float(v), 2) if not isinstance(v, str) else v) for k, v in r.items()}, flush=True)
