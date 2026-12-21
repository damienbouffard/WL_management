"""Attempts to reduce the error of the regional discharge model on floods and low flows (V8 features, same protocol as q_v4_experiments).

All choices are made on DEV (spatial-block CV, 1999-2023). Variants:
  base    y = sqrt(q), unweighted (production v5)
  weight  training days far from the station's median flow get more weight
  root4   y = q ** 0.25 (more weight on low flows)
  log     y = log(q + 0.05 mm/d)
  big     more, deeper trees
The blend of base with another model is computed from the saved predictions.
Run from the project root: python src/q_v6_extremes.py base weight root4 log big
"""
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parent))
from q_v4_experiments import EXP, STRIDE, X, report  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/Level2/q_v6"
TRANSFORM = {"base": (np.sqrt, np.square), "weight": (np.sqrt, np.square), "big": (np.sqrt, np.square),
             "root4": (lambda q: q ** 0.25, lambda y: np.clip(y, 0, None) ** 4),
             "log": (lambda q: np.log(q + 0.05), lambda y: np.exp(y) - 0.05)}


def run(name, mode="dev"):
    feats, params = EXP["V8"]
    params = dict(params)
    if name == "big":
        params.update(n_estimators=1200, learning_rate=0.03, num_leaves=127)
    fwd, back = TRANSFORM[name]
    d = X[X.Q.notna()].copy()
    st = d.drop_duplicates("station").set_index("station")[["x", "ycoord"]]
    k, seed = (8, 0) if mode == "dev" else (6, 7)
    d["block"] = d.station.map(pd.Series(KMeans(k, n_init=10, random_state=seed).fit_predict(st), index=st.index))
    q = d.Q * 86.4 / d.area_km2                                   # mm/day
    d["t"] = fwd(q)
    w = np.ones(len(d))
    if name == "weight":
        y = np.sqrt(q); med = y.groupby(d.station).transform("median"); sd = y.groupby(d.station).transform("std")
        w = 1 + np.minimum(((y - med) / sd).abs().to_numpy(), 4)
    train_ok = (d.date <= "2023-12-31") & (d.date.dt.dayofyear % STRIDE == 0)
    eval_ok = (d.date <= "2023-12-31") if mode == "dev" else d.date.notna()
    d["pred"] = np.nan
    for b in sorted(d.block.unique()):
        tr, te = train_ok & (d.block != b), eval_ok & (d.block == b)
        m = lgb.LGBMRegressor(**params).fit(d.loc[tr, feats], d.loc[tr, "t"], sample_weight=w[tr.to_numpy()])
        d.loc[te, "pred"] = np.clip(back(m.predict(d.loc[te, feats])), 0, None) * d.loc[te, "area_km2"] / 86.4
    return d[d.pred.notna()]


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    mode = "test" if sys.argv[1] == "--test" else "dev"
    for name in sys.argv[2 if mode == "test" else 1:]:
        d = run(name, mode)
        d[["station", "date", "Q", "pred"]].to_csv(OUT / f"pred_{mode}_{name}.csv", index=False, float_format="%.4f")
        r = report(d if mode == "dev" else d[d.date >= "2024-01-01"], name)
        print({k: (round(float(v), 3) if not isinstance(v, str) else v) for k, v in r.items()}, flush=True)
