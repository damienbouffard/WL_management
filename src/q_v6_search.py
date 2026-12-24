"""Regional discharge model v6 search: more flood days in training, tail-aware objectives, hyperparameter search. All choices on DEV only.

Why: the v5 protocol keeps every third day (day of year % 3), which drops two thirds of the flood days; peaks are underestimated by about 20 %.
Variants (all LightGBM on sqrt of specific discharge, features V8, same spatial blocks as q_v4_experiments dev: 8 KMeans blocks, seed 0, 1999-2023):
  keephigh    every third day plus ALL days above the station's 90th percentile of discharge
  keephigh_w  keephigh with weight 3 for days above the station's 99th percentile
  keephigh_big  keephigh with 1200 trees, learning rate 0.03, 127 leaves
  keephigh_q90  keephigh with the quantile objective (alpha 0.9) on sqrt(q); also scored blended 50/50 with keephigh ("keephigh_blend")
  rs1 ... rs6   random hyperparameters (leaves, min child samples, learning rate x trees, column and row fractions, lambda) on keephigh
Scores (stations of the blocks, 1999-2023): median NSE, NSE of log, KGE, volume bias; annual maximum: median signed error (%), share of station-years within 25 %, share of stations with
signed error between -10 % and +10 %; low flow bias. The v5 reference is the same protocol with every third day (results_dev.csv, V8) recomputed here as "base".
Test mode (--test NAME): opened once for the chosen variant: 6 blocks (seed 7), trained on 1999-2023, scored 2024-2026 against the same protocol for the base.
Run: python src/q_v6_search.py base keephigh ...    or    python src/q_v6_search.py --test base keephigh_w
Outputs: data/Level2/q_v6/search_{dev,test}.csv, pred_{mode}_{name}.csv"""
import sys
import time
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
OUT = ROOT / "data/Level2/q_v6"; OUT.mkdir(exist_ok=True)
NJOBS = 4
rng = np.random.default_rng(42)
RS = {f"rs{i + 1}": dict(num_leaves=int(rng.choice([31, 63, 127, 255])), min_child_samples=int(rng.choice([50, 100, 300, 600])), learning_rate=float(rng.choice([0.03, 0.05, 0.08])),
                         n_estimators=int(rng.choice([400, 700, 1000])), colsample_bytree=float(rng.choice([0.5, 0.7, 0.9])), subsample=float(rng.choice([0.5, 0.7, 0.9])), reg_lambda=float(rng.choice([1.0, 5.0, 20.0]))) for i in range(6)}


def run(name, mode):
    feats, params = EXP["V8"]; params = dict(params, n_jobs=NJOBS)
    kind = "keephigh" if name != "base" else "base"
    objective = None
    if name == "keephigh_big":
        params.update(n_estimators=1200, learning_rate=0.03, num_leaves=127)
    if name == "keephigh_q90":
        objective = dict(objective="quantile", alpha=0.9)
    if name in RS:
        params.update(RS[name])
    d = X[X.Q.notna()].copy(); st = d.drop_duplicates("station").set_index("station")[["x", "ycoord"]]
    k, seed = (8, 0) if mode == "dev" else (6, 7)
    d["block"] = d.station.map(pd.Series(KMeans(k, n_init=10, random_state=seed).fit_predict(st), index=st.index))
    y = d.y; dev = d.date <= "2023-12-31"
    p90 = y[dev].groupby(d.station[dev]).quantile(0.90); p99 = y[dev].groupby(d.station[dev]).quantile(0.99)
    high = (y >= d.station.map(p90)); top = (y >= d.station.map(p99)); w = np.where(top, 3.0, 1.0) if name == "keephigh_w" else np.ones(len(d))
    train_ok = dev & ((d.date.dt.dayofyear % STRIDE == 0) | (high if kind == "keephigh" else False)); eval_ok = dev if mode == "dev" else d.date.notna()
    d["pred"] = np.nan
    for b in sorted(d.block.unique()):
        tr, te = train_ok & (d.block != b), eval_ok & (d.block == b)
        m = lgb.LGBMRegressor(**{**params, **(objective or {})}).fit(d.loc[tr, feats], d.loc[tr, "y"], sample_weight=w[tr.to_numpy()])
        d.loc[te, "pred"] = np.clip(m.predict(d.loc[te, feats]), 0, None) ** 2 * d.loc[te, "area_km2"] / 86.4
    return d[d.pred.notna()]


def extra(d):
    rows = []
    for s, g in d.groupby("station"):
        ym = g.groupby(g.date.dt.year).agg(o=("Q", "max"), m=("pred", "max")); ym = ym[ym.o > 0]
        if len(ym) < 3:
            continue
        e = ym.m / ym.o - 1; rows.append(dict(station=s, med=e.median(), within=(e.abs() <= 0.25).mean()))
    t = pd.DataFrame(rows); return dict(max_err_median_pct=100 * t.med.median(), max_within25=t.within.mean(), max_station_within10=(t.med.abs() <= 0.10).mean())


def main():
    mode = "test" if sys.argv[1] == "--test" else "dev"; names = sys.argv[2 if mode == "test" else 1:]; f = OUT / f"search_{mode}.csv"
    res = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["exp"])
    for n in names:
        t0 = time.time(); d = run(n, mode); d[["station", "date", "Q", "pred"]].to_csv(OUT / f"pred_{mode}_{n}.csv", index=False, float_format="%.4f")
        dd = d if mode == "dev" else d[d.date >= "2024-01-01"]; r = report(dd, n); r.update(extra(dd)); r["minutes"] = (time.time() - t0) / 60
        res = pd.concat([res[res.exp != n], pd.DataFrame([r])]); res.to_csv(f, index=False, float_format="%.3f"); print({k: (round(float(v), 3) if not isinstance(v, str) else v) for k, v in r.items()}, flush=True)
        if False and n == "keephigh_q90" and (OUT / f"pred_{mode}_keephigh.csv").exists():   # 50/50 blend of the mean and the 90 % quantile model
            a = pd.read_csv(OUT / f"pred_{mode}_keephigh.csv", parse_dates=["date"]).set_index(["station", "date"]); b = d.set_index(["station", "date"])
            bl = d.copy().set_index(["station", "date"]); bl["pred"] = 0.5 * a.pred.reindex(bl.index) + 0.5 * bl.pred; bl = bl.dropna(subset=["pred"]).reset_index()
            dd = bl if mode == "dev" else bl[bl.date >= "2024-01-01"]; r = report(dd, "keephigh_blend"); r.update(extra(dd)); res = pd.concat([res[res.exp != "keephigh_blend"], pd.DataFrame([r])]); res.to_csv(f, index=False, float_format="%.3f"); print({k: (round(float(v), 3) if not isinstance(v, str) else v) for k, v in r.items()}, flush=True)


if __name__ == "__main__":
    main()
