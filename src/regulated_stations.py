"""Stations without a valid natural-flow comparison (regulated, diverted, or doubtful basin link): learned operation on top of the regional model.

For every river station flagged model_valid = false in sites.json with a linked catchment (data/Level1/catchments/station_catchments.csv) and at least
5 years of discharge: LightGBM on log discharge with the natural flow of the regional model v5 (q_sim_v5.npy, same day and 1, 3, 7, 30-day means), season, day
of week (weekend operation) and the previous-day observed discharge is NOT used (so it stays a model, not persistence). Fitted 1999-2023, tested on 2024-2026
(the independent test period of every model). Compared with: the natural-flow model alone, a seasonal log-linear calibration (model B, ridge on the same
period) and the persistence reference. Output: data/Level2/quality/regulated_scores.csv and figures/regulated_stations.png.
Run from the project root: python src/regulated_stations.py
"""
import json
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parent))
from water_balance import read_station  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
N = ROOT / "data/Level2/national"


def metrics(o, m):
    d = pd.concat([o, m], axis=1).dropna(); d.columns = ["o", "m"]
    if len(d) < 200:
        return {}
    nse = lambda a, b: 1 - ((a - b) ** 2).sum() / ((a - a.mean()) ** 2).sum()  # noqa: E731
    r = np.corrcoef(d.o, d.m)[0, 1]; al = d.m.std() / d.o.std(); be = d.m.mean() / d.o.mean()
    return dict(NSE=nse(d.o, d.m), NSE_log=nse(np.log(d.o.clip(lower=1e-3)), np.log(d.m.clip(lower=1e-3))), KGE=1 - np.sqrt((r - 1) ** 2 + (al - 1) ** 2 + (be - 1) ** 2), bias_pct=100 * (be - 1), n=len(d))


def features(q, idx):
    f = pd.DataFrame(index=idx); lq = np.log(q.clip(lower=1e-3))
    f["lq"] = lq
    for k in (1, 3, 7, 30):
        f[f"lq_m{k}"] = np.log(q.rolling(k, min_periods=1).mean().clip(lower=1e-3))
    f["lq_l1"] = lq.shift(1)
    d = idx.dayofyear.to_numpy(); f["s"] = np.sin(2 * np.pi * d / 365.25); f["c"] = np.cos(2 * np.pi * d / 365.25); f["dow"] = idx.dayofweek.to_numpy()
    return f


def main():
    sites = {r["id"]: r for r in json.load(open(ROOT / "data/Level2/dashboard_v2/sites.json"))["rows"]}
    sc = pd.read_csv(ROOT / "data/Level1/catchments/station_catchments.csv", dtype={"station": str}).set_index("station")
    ids = pd.read_csv(N / "ids.csv"); col = {e: i for i, e in enumerate(ids.EZGNR)}
    dates = pd.DatetimeIndex(pd.read_csv(N / "dates.csv")["date"]); Q = np.load(N / "q_sim_v5.npy", mmap_mode="r")
    rows = []; fig_items = []
    for sid, r in sites.items():
        if r["kind"] != "river" or r.get("model_valid") or sid not in sc.index:
            continue
        e = int(sc.loc[sid, "EZGNR"])
        if e not in col:
            continue
        obs = read_station(sid, "Q").reindex(dates)
        if obs.notna().sum() < 5 * 365:
            continue
        qn = pd.Series(np.asarray(Q[:, col[e]], float), index=dates); X = features(qn, dates)
        vf = X.drop(columns="lq_l1").notna().all(axis=1).to_numpy(); dev = (dates <= "2023-12-31") & obs.notna().to_numpy() & vf; tst = (dates >= "2024-01-01") & obs.notna().to_numpy() & vf
        if dev.sum() < 1500 or tst.sum() < 200:
            continue
        y = np.log(obs.clip(lower=1e-3))
        gb = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.04, num_leaves=15, min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
        cols = [c for c in X.columns if c != "lq_l1"]
        gb.fit(X.loc[dev, cols], y[dev]); learned = pd.Series(np.nan, index=dates); learned[vf] = np.exp(gb.predict(X.loc[vf, cols]))
        rd = Ridge(alpha=1.0).fit(X.loc[dev, ["lq", "lq_m7", "s", "c"]], y[dev]); calib = pd.Series(np.nan, index=dates); calib[vf] = np.exp(rd.predict(X.loc[vf, ["lq", "lq_m7", "s", "c"]]))
        pers = obs.shift(1)
        for name, m in (("natural model", qn), ("seasonal calibration", calib), ("learned operation", learned), ("persistence", pers)):
            for per, mask in (("development", dev), ("test", tst)):
                mm = metrics(obs[mask], m[mask])
                if mm:
                    rows.append(dict(station=sid, name=r["name"], area=r.get("area"), hp=r.get("hp"), model=name, period=per, **mm))
        fig_items.append((sid, r["name"], obs, qn, learned))
    d = pd.DataFrame(rows); (ROOT / "data/Level2/quality").mkdir(parents=True, exist_ok=True)
    d.to_csv(ROOT / "data/Level2/quality/regulated_scores.csv", index=False, float_format="%.3f")
    t = d[d.period == "test"].groupby("model")[["NSE", "NSE_log", "KGE", "bias_pct"]].median().round(3); print(d.station.nunique(), "stations\n", t)
    # add the scores to the quality table of the dashboard (data/Level2/dashboard_v2/quality.json, written by station_quality.py; rows of regulated stations are replaced)
    qp = ROOT / "data/Level2/dashboard_v2/quality.json"; qj = json.load(open(qp)); byid = {r["id"]: r for r in qj["rows"]}
    key = {"natural model": "natural", "seasonal calibration": "calibrated", "learned operation": "learned", "persistence": "persistence"}
    for sid, g in d.groupby("station"):
        row = byid.setdefault(sid, {"id": sid}); row["Q"] = {}
        for r in g.itertuples():
            row["Q"].setdefault(key[r.model], {})[r.period] = {k: round(float(getattr(r, k)), 3) for k in ("KGE", "NSE", "NSE_log", "bias_pct", "n")}
        tt = g[(g.period == "test") & (g.model != "persistence")].set_index("model").KGE; row["best"] = {"Q": [key[tt.idxmax()], "KGE", round(float(tt.max()), 3)]}; row["regulated"] = True
    qj["rows"] = list(byid.values()); json.dump(qj, open(qp, "w"), separators=(",", ":"))
    top = sorted(fig_items, key=lambda x: -(x[2].notna().sum()))[:8]
    fig, ax = plt.subplots(len(top), 1, figsize=(12, 2.0 * len(top)), constrained_layout=True)
    for a, (sid, nm, obs, qn, lr) in zip(np.atleast_1d(ax), top):
        m = obs.index >= "2024-01-01"; a.plot(obs[m], "k", lw=0.8, label="observed"); a.plot(qn[m], color="#d6604d", lw=0.7, label="natural model"); a.plot(lr[m], color="#2e7d32", lw=0.8, label="learned operation"); a.set_ylabel(nm[:28], fontsize=7)
    np.atleast_1d(ax)[0].legend(ncol=3, frameon=False, fontsize=7); fig.savefig(ROOT / "figures/regulated_stations.png", dpi=120)


if __name__ == "__main__":
    main()
