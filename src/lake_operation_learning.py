"""Learned lake operation, tested with rolling origins (no operating rules needed).

For every lake: LightGBM predicts the change of the outflow from the last observed one, qout(t0+k) - qout(t0), k = 1..5 days, from the last outflow and its lags (1, 2, 3, 7 days),
level and level changes (1, 3, 7 days), inflow at t0, at t0+k, mean inflow t0+1..t0+k and of the last 7 days (perfect inflow, as in the routing test of forecast_lakes.py), season, weekday of the
target day and the lead k. The level path follows from the water balance with the predicted outflow. Training: all origins before the test year (minus 5 days); test years 2024, 2025, 2026
(model refitted for every test year) and, for stability, 2015-2023. Compared with persistence of the level, with holding the last outflow ("hold outflow"), and with the fitted rule of
forecast_lakes.py (lake_skill.csv, 2024-2026, includes its outflow correction and shrinkage).
Outputs: data/Level2/forecast/lake_learning_scores.csv, lake_learning_models/*.txt (model trained on 1999-2023 for deployment), figures/lake_learning.png
Run: python src/lake_operation_learning.py"""
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forecast_lakes as F  # noqa: E402
import hybrid_aare as H  # noqa: E402
import hybrid_basins as B  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
BAL = {"Lucerne": "Vierwaldstättersee", "Geneva": "Léman"}
LEADS = (1, 2, 3, 4, 5)
PAR = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, n_jobs=1, verbose=-1)
NOQ = "--no-outflow" in sys.argv   # variant without the outflow features (for lakes without an outlet gauge the last outflow is not known on the forecast day)
FEATS = ["q0", "q1", "q2", "q3", "q7", "h0", "dh1", "dh3", "dh7", "qin0", "qink", "qinm", "qin7", "sin", "cos", "wd", "k"]
if NOQ:
    FEATS = [f for f in FEATS if f not in ("q0", "q1", "q2", "q3", "q7")]
SUF = "_noq" if NOQ else ""


def series(c, rule):
    F.LAKE_BAL = F.LAKE_BAL if F.LAKE_BAL is not None else pd.read_csv(H.ROOT / "data/Level2/lake_balance_daily.csv", parse_dates=["date"])
    d = F.LAKE_BAL[F.LAKE_BAL.lake == BAL.get(c["lake"], c["lake"])].set_index("date")
    qo = d.qout_obs.where(d.qout_obs.notna(), d.qout_reconstructed).reindex(H.dates)
    return qo, rule["level"].reindex(H.dates), pd.Series(np.asarray(rule["proxy"]), index=H.dates) if not isinstance(rule["proxy"], pd.Series) else rule["proxy"].reindex(H.dates)


def table(qo, h, qin, area):
    rows = []
    base = pd.DataFrame({"q0": qo, "q1": qo.shift(1), "q2": qo.shift(2), "q3": qo.shift(3), "q7": qo.shift(7), "h0": h, "dh1": h - h.shift(1), "dh3": h - h.shift(3), "dh7": h - h.shift(7), "qin0": qin, "qin7": qin.rolling(7).mean()})
    for k in LEADS:
        x = base.copy(); x["k"] = k; x["qink"] = qin.shift(-k); x["qinm"] = sum(qin.shift(-j) for j in range(1, k + 1)) / k
        tgt = x.index + pd.Timedelta(days=k); x["wd"] = tgt.dayofweek; doy = tgt.dayofyear; x["sin"] = np.sin(2 * np.pi * doy / 365.25); x["cos"] = np.cos(2 * np.pi * doy / 365.25)
        x["dq"] = qo.shift(-k) - qo; x["h_true"] = h.shift(-k); x["t0"] = x.index; x["inflow_sum"] = sum(qin.shift(-j) for j in range(1, k + 1)) * 86400 / area   # m3 per day-sum, in m of level over the lake surface
        x["h_hold"] = h + (x.inflow_sum - k * x.q0 * 86400 / area); rows.append(x)
    return pd.concat(rows)


def rolling(t, test_years, area):
    out = []
    for yr in test_years:
        tr = t[(t.t0 < pd.Timestamp(f"{yr}-01-01") - pd.Timedelta(days=5)) & t.dq.notna() & t[FEATS].notna().all(axis=1)]; te = t[(t.t0.dt.year == yr) & t.h_true.notna() & t[FEATS].notna().all(axis=1) & t.h0.notna()]
        if len(tr) < 1500 or te.empty:
            continue
        m = lgb.LGBMRegressor(**PAR).fit(tr[FEATS], tr.dq); te = te.copy(); dq = m.predict(te[FEATS])
        te["h_learn"] = te.h0 + te.inflow_sum - te.k * (te.q0 + 0) * 86400 / area - 0.0   # placeholder replaced below
        # level after k days: h0 + sum_j (qin_j - qout_j) with qout_j predicted for lead j; the model predicts each lead independently, so qout_j is taken from the model at lead j for the same origin
        te["dq_pred"] = dq
        tr2 = tr[tr.h_true.notna() & tr.h0.notna()]; m2 = lgb.LGBMRegressor(**PAR).fit(tr2[FEATS], tr2.h_true - tr2.h0); te["dh_pred"] = m2.predict(te[FEATS])   # direct level change
        out.append(te)
    return pd.concat(out) if out else pd.DataFrame()


def level_paths(te, area):
    """Cumulative balance with the predicted outflow of every lead (needs all leads of an origin)."""
    p = te.pivot_table(index="t0", columns="k", values=["dq_pred", "q0", "qin_day"], aggfunc="first")
    return p


def main():
    fst = set(pd.read_csv(sorted((F.OUTD).glob("forecast_members_*.csv"))[-1], dtype={"station": str}).station); items = []
    for name in ("reuss", "rhone"):
        c = B.setup(name); items.append((c, B.fit_rule(c)))
    for name in F.GENERIC:
        c = F.generic_config(name, fst); rule, _ = F.generic_rule(c); items.append((c, rule))
    sk = pd.read_csv(F.OUTD / "lake_skill.csv"); rows = []
    for c, rule in items:
        lake = c["lake"]
        try:
            qo, h, qin = series(c, rule)
        except Exception as e:   # noqa: BLE001
            print(lake, "skipped:", e); continue
        area = c["area"]; t = table(qo, h, qin, area); t["qin_day"] = np.nan; t["h0"] = t["h0"]
        # daily inflow of each lead day for the cumulative balance
        for k in LEADS:
            t.loc[t.k == k, "qin_day"] = qin.shift(-k).reindex(t.loc[t.k == k, "t0"]).to_numpy()
        res = []
        for yrs, label in (((2024, 2025, 2026), "2024-2026"), (tuple(range(2015, 2024)), "2015-2023")):
            te = rolling(t, yrs, area)
            if te.empty:
                continue
            piv = te.pivot_table(index="t0", columns="k", values=["dq_pred", "qin_day"], aggfunc="first"); q0 = te.groupby("t0").q0.first(); h0 = te.groupby("t0").h0.first(); ht = te.pivot_table(index="t0", columns="k", values="h_true", aggfunc="first")
            ok = piv.notna().all(axis=1) & ht.notna().all(axis=1); piv, q0, h0, ht = piv[ok], q0[ok], h0[ok], ht[ok]
            for k in LEADS:
                lev = h0.copy(); hold = h0.copy()
                for j in range(1, k + 1):
                    qj = q0 + piv["dq_pred"][j]; lev = lev + (piv["qin_day"][j] - qj) * 86400 / area; hold = hold + (piv["qin_day"][j] - q0) * 86400 / area
                e_l, e_h, e_p = lev - ht[k], hold - ht[k], h0 - ht[k]
                tk = te[te.k == k].dropna(subset=["dh_pred", "h_true", "h0"]); e_d = tk.h0 + tk.dh_pred - tk.h_true; e_pk = tk.h0 - tk.h_true
                res.append(dict(lake=lake, period=label, lead=k, rmse_learned_level_m=float(np.sqrt((e_d ** 2).mean())), rmse_persistence_all_m=float(np.sqrt((e_pk ** 2).mean())), rmse_learned_m=float(np.sqrt((e_l ** 2).mean())), rmse_hold_outflow_m=float(np.sqrt((e_h ** 2).mean())), rmse_persistence_m=float(np.sqrt((e_p ** 2).mean())), n=len(ok[ok])))
        r = pd.DataFrame(res)
        s = sk[sk.lake == lake].set_index("lead").rmse_routing_m; r["rmse_rule_routing_m"] = [s.get(l, np.nan) if p == "2024-2026" else np.nan for l, p in zip(r.lead, r.period)]; rows.append(r)
        a = r[(r.period == "2024-2026") & r.lead.isin([1, 3, 5])]; print(lake, a[["lead", "rmse_learned_level_m", "rmse_learned_m", "rmse_rule_routing_m", "rmse_persistence_m"]].round(3).to_string(index=False, header=False).replace("\n", " | "), flush=True)
        # deployment model: all origins to 2023
        trn = t[(t.t0 < "2024-01-01") & t.h_true.notna() & t.h0.notna() & t[FEATS].notna().all(axis=1)]
        if len(trn) > 1500:   # deployment model: direct level change k days ahead, all origins to 2023
            (F.OUTD / "lake_learning_models").mkdir(exist_ok=True); lgb.LGBMRegressor(**PAR).fit(trn[FEATS], trn.h_true - trn.h0).booster_.save_model(str(F.OUTD / "lake_learning_models" / f"{lake}{SUF}.txt"))
    R = pd.concat(rows); R.to_csv(F.OUTD / f"lake_learning_scores{SUF}.csv", index=False, float_format="%.4f")
    a = R[R.period == "2024-2026"].copy(); fig, ax = plt.subplots(3, 4, figsize=(15, 8), constrained_layout=True)
    for axx, (lake, g) in zip(ax.flat, a.groupby("lake")):
        for col, st, lab in (("rmse_persistence_m", "--", "persistence"), ("rmse_hold_outflow_m", ":", "hold outflow"), ("rmse_rule_routing_m", "-", "fitted rule (+shrinkage)"), ("rmse_learned_m", "-", "learned outflow + balance"), ("rmse_learned_level_m", "-", "learned level change")):
            axx.plot(g.lead, g[col] * 100, st, marker="o", ms=3, label=lab)
        axx.set_title(lake, fontsize=9); axx.set_xlabel("lead (days)", fontsize=8); axx.set_ylabel("RMSE (cm)", fontsize=8)
    ax.flat[0].legend(fontsize=7, frameon=False); fig.savefig(H.ROOT / f"figures/lake_learning{SUF}.png", dpi=130)
    print("done")


if __name__ == "__main__":
    main()
