"""Hybrid + LightGBM coupling: a second-stage LightGBM that takes the discharge of the first-stage LightGBM (features V8) together with the
state and discharge of the hybrid model, and predicts the observed discharge.

Honest design: stage two is trained on the training stations only, and only on the warm dry years, which neither the hybrid networks nor
the first-stage LightGBM saw in training (so both inputs are out of time there, as they are for the test). The warm dry years are
cross-fitted (train on four, predict the fifth); 2024-2026 are predicted by the model trained on all five. The test gauges are left out of
everything (as in hybrid_aare.py, hybrid_basins.py).

Run from the project root, after the hybrid networks of the basin exist:  python src/hybrid_lgb_coupling.py aare|reuss|rhone [_lq]
Outputs: data/Level2/hybrid/{basin}_coupling_scores.csv
"""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hybrid_aare as H  # noqa: E402
import hybrid_aare_eval as E  # noqa: E402
import hybrid_basins as B  # noqa: E402

PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=10.0, verbose=-1)
STATIC = ["area_km2", "mean_z", "gs", "hpn_qs", "hpn_res"]


def mm(q, st):   # m3/s -> mm/d, columns are stations
    return q * 86.4 / H.D.loc[st, "area_km2"].to_numpy(float)


def frame(g, hq, swe, mb, om, st, ref_dates):
    """Long table (date, station) of stage-two features."""
    gm, hm = mm(g[st], st), mm(hq[st], st)
    rows = []
    for j, s in enumerate(st):
        f = pd.DataFrame({"g": np.sqrt(gm[s].clip(lower=0)), "h": np.sqrt(hm[s].clip(lower=0)), "swe": np.log1p(swe[s]), "mb": mb[s]}, index=ref_dates)
        f["hm7"] = np.sqrt(hm[s].rolling(7, min_periods=1).mean().clip(lower=0)); f["gm30"] = np.sqrt(gm[s].rolling(30, min_periods=10).mean().clip(lower=0))
        f["diff"] = f.h - f.g; f["doy_s"] = np.sin(2 * np.pi * ref_dates.dayofyear / 365.25); f["doy_c"] = np.cos(2 * np.pi * ref_dates.dayofyear / 365.25)
        for c in STATIC:
            f[c] = H.D.loc[s, c]
        f["y"] = np.sqrt(om[s].clip(lower=0)); f["station"] = s
        rows.append(f.reset_index(names="date"))
    return pd.concat(rows, ignore_index=True)


def main(basin, var=""):
    import torch
    torch.set_num_threads(3)
    if basin == "aare":
        T = list(H.GAUGES); train_st = H.training_stations()
        units = sorted(set(T + E.LAKE_UNITS + train_st)); hy = lambda st: E.run_hybrid(st, train_st)  # noqa: E731
    else:
        c = B.setup(basin); T = list(c["gauges"]); train_st = H.training_stations(c["target"]); units = sorted(set(T + c["units"] + train_st))
        hy = lambda st: B.run_hybrid(c, st, train_st, "_" + basin + var)  # noqa: E731
    hq, swe, mb = hy(units)
    model = E.train_lgb(train_st); stations = sorted(set(T + train_st)); g = E.run_lgb(model, stations)
    obs = pd.concat({s: H.read_station(s, "Q").reindex(H.dates) for s in stations}, axis=1)
    X = frame(g.reindex(H.dates), hq, swe, mb, mm(obs, stations), stations, H.dates)
    cols = [k for k in X.columns if k not in ("date", "station", "y")]
    year = X.date.dt.year; ok = X.y.notna() & X.g.notna() & X.h.notna() & (X.date >= "2000-01-01")
    pred = pd.Series(np.nan, X.index)
    trs = X.station.isin(train_st)
    for yr in H.WARM_DRY:   # cross-fit over the warm dry years
        tr = ok & trs & year.isin(H.WARM_DRY) & (year != yr); te = ok & (year == yr)
        pred[te] = lgb.LGBMRegressor(**PARAMS).fit(X.loc[tr, cols], X.loc[tr, "y"]).predict(X.loc[te, cols])
    tr = ok & trs & year.isin(H.WARM_DRY); te = ok & (year >= 2024)
    pred[te] = lgb.LGBMRegressor(**PARAMS).fit(X.loc[tr, cols], X.loc[tr, "y"]).predict(X.loc[te, cols])
    X["coupled"] = pred
    area = H.D.loc[X.station, "area_km2"].to_numpy(float)
    q = lambda col: pd.Series(np.clip(X[col].to_numpy(), 0, None) ** 2 * area / 86.4, X.index)  # noqa: E731
    X["Q_lgb"], X["Q_hyb"], X["Q_coupled"] = q("g"), q("h"), q("coupled"); X["Q_blend"] = 0.5 * (X.Q_lgb + X.Q_hyb)
    X["Q_obs"] = X.y ** 2 * area / 86.4
    rows = []
    for st_group, name in ((T, "test gauges (left out)"), ([s for s in train_st if s != "x"], "training stations (warm years cross-fitted)")):
        for per, mask in (("warm dry years", year.isin(H.WARM_DRY)), ("2024-2026", year >= 2024)):
            for s in st_group:
                d = X[(X.station == s) & mask & ok & X.coupled.notna()]
                if len(d) < 300:
                    continue
                for m in ("Q_hyb", "Q_lgb", "Q_blend", "Q_coupled"):
                    r = E.metrics(d.set_index("date").Q_obs, d.set_index("date")[m], lambda i: np.ones(len(i), bool))
                    if r:
                        rows.append(dict(group=name, station=s, period=per, model=m, **r))
    t = pd.DataFrame(rows); t.to_csv(H.OUT / f"{basin}{var}_coupling_scores.csv", index=False, float_format="%.3f")
    for grp, d in t.groupby("group"):
        print(f"\n=== {basin}: {grp} ===")
        if grp.startswith("test"):
            print(d.pivot_table(index=["station", "period"], columns="model", values="nse").round(2).to_string())
        a = d.assign(low=d.low.abs(), peak=d.peak.abs(), vol=d.vol.abs()).groupby(["period", "model"])[["nse", "nse_log", "vol", "low", "peak"]].median()
        print("medians:\n", a.round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "")
