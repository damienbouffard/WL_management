"""Guess the operating rule: learn outflow = f(level, day of year, level trend) per lake with year-blocked cross-validation,
then look at the residual (observed minus rule) before the annual flood peaks.
A positive residual in the days before a peak means the outflow was raised beyond what level and trend explain (anticipation).
Outputs: data/Level2/lake_policy_scores.csv, data/Level2/lake_policy_residuals.csv, figures/lake_policy_model.png
"""
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from lake_operations import LAKES, lev, out  # reuse the series (the module prints its summary on import)

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sc, res_all = [], []
fig, axs = plt.subplots(2, 4, figsize=(16, 7))
for ax, lake in zip(axs.flat, lev):
    d = pd.concat([lev[lake].rename("h"), out[lake].rename("q")], axis=1).dropna()
    d = d[d.index >= "1985-01-01"]
    d["doy"] = np.minimum(d.index.dayofyear, 365)
    d["dh1"] = d.h.diff(1) * 100; d["dh3"] = d.h.diff(3) * 100; d["dh7"] = d.h.diff(7) * 100
    d["q_prev"] = d.q.shift(1)
    d = d.dropna()
    yrs = np.array(sorted(set(d.index.year))); fold = {y: i % 5 for i, y in enumerate(yrs)}; f = d.index.year.map(fold).to_numpy()
    sets = {"level+season": ["h", "doy"], "+trend": ["h", "doy", "dh1", "dh3", "dh7"]}
    pred = {}
    for name, cols in sets.items():
        p = np.zeros(len(d))
        for k in range(5):
            m = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=30, verbose=-1)
            m.fit(d.loc[f != k, cols], d.loc[f != k, "q"]); p[f == k] = m.predict(d.loc[f == k, cols])
        pred[name] = p
        nse = 1 - ((d.q - p) ** 2).sum() / ((d.q - d.q.mean()) ** 2).sum()
        hi = d.h >= d.h.quantile(0.95)
        nse_hi = 1 - ((d.q[hi] - p[hi]) ** 2).sum() / ((d.q[hi] - d.q[hi].mean()) ** 2).sum()
        rm = np.sqrt(((d.q - p) ** 2).mean())
        sc.append(dict(lake=lake, model=name, nse=round(nse, 3), nse_top5pct_levels=round(nse_hi, 3), rmse_m3s=round(rm, 1), mean_q=round(d.q.mean(), 1)))
    d["res"] = d.q - pred["level+season"]
    pk = d.h.groupby(d.index.year).idxmax()
    thr = d.h.loc[pk].quantile(0.6)
    pk = [p for p in pk if d.h[p] >= thr and (p - pd.Timedelta(days=14)) in d.index]
    for k in range(-14, 8):
        ix = [p + pd.Timedelta(days=k) for p in pk]; ix = [i for i in ix if i in d.index]
        res_all.append(dict(lake=lake, k=k, n=len(ix), res_mean=d.res.loc[ix].mean(), res_med=d.res.loc[ix].median(), res_rel=(d.res.loc[ix] / d.q.loc[ix]).mean()))
    ax.scatter(d.q, pred["+trend"], s=1, alpha=0.2, color="C0"); mx = d.q.max(); ax.plot([0, mx], [0, mx], "k", lw=0.7)
    ax.set_title(f"{lake}: NSE {sc[-1]['nse']}"); ax.set_xlabel("Observed outflow (m³/s)"); ax.set_ylabel("Predicted")
fig.suptitle("Outflow predicted from level, season and level trend (5-fold CV by year, 1985-2026)")
fig.tight_layout(); fig.savefig(ROOT / "figures/lake_policy_model.png", dpi=130)
S = pd.DataFrame(sc); R = pd.DataFrame(res_all)
S.to_csv(ROOT / "data/Level2/lake_policy_scores.csv", index=False); R.round(3).to_csv(ROOT / "data/Level2/lake_policy_residuals.csv", index=False)
print(S.to_string(index=False))
print(R[R.k.isin([-7, -5, -3, -1, 0])].pivot(index="lake", columns="k", values="res_rel").round(2).to_string())
