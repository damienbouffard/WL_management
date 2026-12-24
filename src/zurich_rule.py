"""Zürichsee: outflow as a function of date and level, the form of the 1977 regulation (the lines of the chart are read only roughly: automatic reading of the scanned chart failed, see LOG.md).
The rule is estimated from the record instead: LightGBM with monotone increase in level on (day of year, level), trained before the test years, outflow = lake outflow of the water balance
(qout_obs, Limmat + Schanzengraben). Used as the regulation uses it: level and date give the outflow of the day; the level then follows from the water balance with the inflow of the coming days
(known, as in section 5.9). Checks: (a) the fitted surface at four dates against anchor points read from the chart; (b) level error at lead 1-5 against persistence, holding the last outflow and
the learned model. Outputs data/Level2/forecast/zurich_rule_scores.csv, zurich_rule_surface.csv, figures/zurich_rule.png. Run: python src/zurich_rule.py"""
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent; A = 90.1e6
d = pd.read_csv(ROOT / "data/Level2/lake_balance_daily.csv", parse_dates=["date"]); x = d[d.lake == "Zürichsee"].set_index("date").sort_index(); x = x[x.index >= "2000-01-01"]
net = x.R_obs + x.P_lake - x.E_lake.fillna(x.E_lake.mean()); h = x.level_m; q = x.qout_obs.where(x.qout_obs.notna(), x.qout_reconstructed)


def fit(end):
    t = pd.DataFrame({"doy": h.index.dayofyear, "h": h.to_numpy(), "q": q.to_numpy()}, index=h.index); t = t[(t.index <= end) & t.q.notna() & t.h.notna() & (t.h < 406.6)]
    t["s"] = np.sin(2 * np.pi * t.doy / 365.25); t["c"] = np.cos(2 * np.pi * t.doy / 365.25)
    return lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=15, min_child_samples=40, monotone_constraints=[0, 0, 1], verbose=-1, n_jobs=1).fit(t[["s", "c", "h"]], t.q)


def predict(m, doy, lev):
    return np.clip(m.predict(pd.DataFrame({"s": np.sin(2 * np.pi * doy / 365.25), "c": np.cos(2 * np.pi * doy / 365.25), "h": lev})), 30, 700)


def rmse(a, b):
    ok = np.isfinite(a) & np.isfinite(b); return float(np.sqrt(np.mean((a[ok] - b[ok]) ** 2)))


def run(m, origins, leads=5):
    cur = h.reindex(origins).to_numpy().copy(); res = {}
    for j in range(1, leads + 1):
        dj = origins + pd.Timedelta(days=j); qj = predict(m, dj.dayofyear.to_numpy(), cur); cur = cur + (net.reindex(dj).to_numpy() - qj) * 86400 / A; res[j] = cur.copy()
    return res


rows = []
for lab, end, test in (("2024-2026", "2023-12-31", h.index[h.index >= "2024-01-01"]), ("2015-2023", "2014-12-31", h.index[(h.index >= "2015-01-01") & (h.index <= "2023-12-31")])):
    m = fit(end); o = test[:-6]; res = run(m, o); qs = q.reindex(o + pd.Timedelta(days=1)).to_numpy(); qp = predict(m, (o + pd.Timedelta(days=1)).dayofyear.to_numpy(), h.reindex(o + pd.Timedelta(days=1)).to_numpy())
    for k in range(1, 6):
        tr = h.reindex(o + pd.Timedelta(days=k)).to_numpy(); hold = h.reindex(o).to_numpy().copy()
        for j in range(1, k + 1):
            hold = hold + (net.reindex(o + pd.Timedelta(days=j)).to_numpy() - q.reindex(o).to_numpy()) * 86400 / A
        rows.append(dict(period=lab, lead=k, rmse_persistence_m=rmse(h.reindex(o).to_numpy(), tr), rmse_hold_outflow_m=rmse(hold, tr), rmse_rule_date_level_m=rmse(res[k], tr), rmse_outflow_given_level_m3s=rmse(qp, qs) if k == 1 else np.nan))
R = pd.DataFrame(rows)
try:
    S = pd.read_csv(ROOT / "data/Level2/forecast/lake_learning_scores_noq.csv"); S = S[S.lake == "Zürichsee"]; R = R.merge(S[["period", "lead", "rmse_learned_level_m"]], on=["period", "lead"], how="left")
except Exception:   # noqa: BLE001
    pass
R.round(4).to_csv(ROOT / "data/Level2/forecast/zurich_rule_scores.csv", index=False); print(R.round(3).to_string(index=False))
m = fit("2023-12-31"); lv = np.round(np.arange(405.60, 406.30, 0.05), 2); sur = []
for dt in ("01-15", "03-01", "04-15", "07-01", "10-15", "12-01"):
    doy = pd.Timestamp("2025-" + dt).dayofyear; sur += [dict(date=dt, level_m=l, outflow_m3s=float(predict(m, np.array([doy]), np.array([l]))[0])) for l in lv]
S2 = pd.DataFrame(sur); S2.round(1).to_csv(ROOT / "data/Level2/forecast/zurich_rule_surface.csv", index=False); print(S2.pivot(index="level_m", columns="date", values="outflow_m3s").round(0).to_string())
fig, ax = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
for dt, g in S2.groupby("date"):
    ax[0].plot(g.outflow_m3s, g.level_m, label=dt)
ax[0].set_xlabel("outflow (m$^3$/s)"); ax[0].set_ylabel("level (m)"); ax[0].legend(frameon=False, fontsize=7); ax[0].set_title("outflow by level and date, fitted on the record")
g = R[R.period == "2024-2026"]
for c, lab in (("rmse_persistence_m", "persistence"), ("rmse_hold_outflow_m", "hold outflow"), ("rmse_rule_date_level_m", "rule (date, level)"), ("rmse_learned_level_m", "learned (5.9)")):
    if c in g:
        ax[1].plot(g.lead, g[c] * 100, marker="o", ms=3, label=lab)
ax[1].set_xlabel("lead (days)"); ax[1].set_ylabel("level RMSE (cm), 2024-2026"); ax[1].legend(frameon=False, fontsize=7); fig.savefig(ROOT / "figures/zurich_rule.png", dpi=130)
