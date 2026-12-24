"""Lake Geneva: the regulation of the Geneva regulation RMORN (17 Sept 1997, version 2018) written as an outflow rule, tested against the record.

Rule (articles 1, 2, 11, 12 of the regulation): the operator steers the level to the target of the month (data/Level1/regulation/lake_limits_2026-12-24.csv: 372.10 m January, 371.90 February,
371.80 March, 371.70 April and May, 372.30 June to December; the monthly values are taken at mid-month and interpolated linearly between months) with an outflow limited to 50-550 m3/s
(article 11; the upper limit is lifted at high water: here 800 m3/s). Anticipation (article 12) is obtained by using the inflow of the coming days. For each day j of the horizon:
    outflow_j = clip( net_inflow_j + (h_{j-1} - target_j) * A / (86400 * tau), 50, 800 )  with the level h_j following from the water balance,
i.e. the level relaxes to the target with time constant tau (days). Parameters: tau (grid search on the years before the test) and, in the variant 'practice', targets equal to the mean level of the
month 2000 to the year before the test. Inflow (net of rain and evaporation on the lake) is the one of the water balance (as in lake_operation_learning.py: inflow known).
Test: rolling origins 2024-2026 (parameters before 2024) and 2015-2023 (parameters 2000-2014), lead 1 to 5 days; compared with persistence, with holding the last outflow and with the learned level
change (data/Level2/forecast/lake_learning_scores_noq.csv). Outputs data/Level2/forecast/leman_rule_scores.csv, figures/leman_rule.png. Run: python src/leman_rule.py"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent; A = 580.03e6
d = pd.read_csv(ROOT / "data/Level2/lake_balance_daily.csv", parse_dates=["date"]); x = d[d.lake == "Léman"].set_index("date").sort_index()
x = x[x.index >= "2000-01-01"]; net = (x.R_obs + x.P_lake - x.E_lake.fillna(x.E_lake.mean())); h = x.level_m; q = x.qout_obs.where(x.qout_obs.notna(), x.qout_reconstructed)
L = pd.read_csv(ROOT / "data/Level1/regulation/lake_limits_2026-12-24.csv"); v = lambda it: float(L[(L.lake == "Léman") & (L.item == it)].value.iloc[0])  # noqa: E731
DOC = {1: v("monthly_level_jan"), 2: v("monthly_level_feb"), 3: v("monthly_level_mar"), 4: v("monthly_level_apr_may"), 5: v("monthly_level_apr_may"), **{m: v("monthly_level_jun_dec") for m in range(6, 13)}}
QMIN, QMAX = v("min_outflow"), 800.0


def target_fn(month_vals):
    def f(dates):
        out = []
        for t in dates:   # linear interpolation between mid-month values
            m = t.month; frac = (t.day - 15) / 30.0; m2 = (m % 12) + 1 if frac >= 0 else ((m - 2) % 12) + 1
            out.append(month_vals[m] + abs(frac) * (month_vals[m2] - month_vals[m]))
        return np.array(out)
    return f


def simulate(tau, tfun, origins, leads=5):
    """Level after k days (k=1..leads) from every origin, rule outflow and the inflow of the following days."""
    hh = h.reindex(origins).to_numpy(); res = {}; cur = hh.copy(); qq = {}
    for j in range(1, leads + 1):
        dj = origins + pd.Timedelta(days=j); nj = net.reindex(dj).to_numpy(); tj = tfun(dj)
        qj = np.clip(nj + (cur - tj) * A / (86400 * tau), QMIN, QMAX); cur = cur + (nj - qj) * 86400 / A; res[j] = cur.copy(); qq[j] = qj
    return res, qq


def rmse(a, b):
    m = np.isfinite(a) & np.isfinite(b); return float(np.sqrt(np.mean((a[m] - b[m]) ** 2)))


def evaluate(train_end, test_idx, label):
    tr = h.index[(h.index <= train_end) & (h.index >= "2000-01-01")]; prac = h[h.index <= train_end].groupby(h[h.index <= train_end].index.month).mean().to_dict()
    best = {}
    for name, mv in (("regulation", DOC), ("practice", prac)):
        tf = target_fn(mv); sc = []
        for tau in (1, 2, 3, 5, 7, 10, 15, 20, 30):
            res, _ = simulate(tau, tf, tr[::3][:-6]); sc.append((np.mean([rmse(res[k], h.reindex(tr[::3][:-6] + pd.Timedelta(days=k)).to_numpy()) for k in (1, 3, 5)]), tau))
        best[name] = (min(sc)[1], tf)
    rows = []; o = test_idx[:-6]
    for k in (1, 2, 3, 4, 5):
        truth = h.reindex(o + pd.Timedelta(days=k)).to_numpy(); r = dict(period=label, lead=k, n=int(np.isfinite(truth).sum()), rmse_persistence_m=rmse(h.reindex(o).to_numpy(), truth))
        hold = h.reindex(o).to_numpy().copy(); q0 = q.reindex(o).to_numpy()
        for j in range(1, k + 1):
            hold = hold + (net.reindex(o + pd.Timedelta(days=j)).to_numpy() - q0) * 86400 / A
        r["rmse_hold_outflow_m"] = rmse(hold, truth)
        for name, (tau, tf) in best.items():
            res, _ = simulate(tau, tf, o); r[f"rmse_rule_{name}_m"] = rmse(res[k], truth); r[f"tau_{name}_days"] = tau
        rows.append(r)
    return rows, best


rows = []
r1, b1 = evaluate(pd.Timestamp("2023-12-31"), h.index[h.index >= "2024-01-01"], "2024-2026"); r2, b2 = evaluate(pd.Timestamp("2014-12-31"), h.index[(h.index >= "2015-01-01") & (h.index <= "2023-12-31")], "2015-2023")
R = pd.DataFrame(r1 + r2)
try:
    S = pd.read_csv(ROOT / "data/Level2/forecast/lake_learning_scores_noq.csv"); S = S[S.lake.isin(["Geneva", "Léman"])]; R = R.merge(S[["period", "lead", "rmse_learned_level_m"]], on=["period", "lead"], how="left")
except Exception:   # noqa: BLE001
    pass
R.round(4).to_csv(ROOT / "data/Level2/forecast/leman_rule_scores.csv", index=False)
print(R[["period", "lead", "n", "rmse_persistence_m", "rmse_hold_outflow_m", "rmse_rule_regulation_m", "rmse_rule_practice_m"] + (["rmse_learned_level_m"] if "rmse_learned_level_m" in R else [])].round(3).to_string(index=False))
print("tau regulation / practice, 2024-26:", b1["regulation"][0], b1["practice"][0])
# outflow of the rule against the observed outflow, 2024-2026, lead 1 (fraction of days within 10 % or 20 m3/s)
o = h.index[h.index >= "2024-01-01"][:-6]; res, qq = simulate(b1["practice"][0], b1["practice"][1], o); qo = q.reindex(o + pd.Timedelta(days=1)).to_numpy(); ok = np.isfinite(qo) & np.isfinite(qq[1])
print("outflow lead 1, rule 'practice': RMSE %.0f m3/s, correlation %.2f, share within 20 m3/s %.2f" % (rmse(qq[1], qo), np.corrcoef(qq[1][ok], qo[ok])[0, 1], np.mean(np.abs(qq[1][ok] - qo[ok]) <= 20)))
fig, ax = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
for per, st in (("2024-2026", "-"), ("2015-2023", "--")):
    g = R[R.period == per]
    for c, lab, col in (("rmse_persistence_m", "persistence", "#888"), ("rmse_rule_regulation_m", "regulation targets", "#1b6ca8"), ("rmse_rule_practice_m", "practice targets", "#d1700f"), ("rmse_learned_level_m", "learned (section 5.9)", "#2e7d32")):
        if c in g:
            ax[0].plot(g.lead, g[c] * 100, st, color=col, marker="o", ms=3, label=f"{lab}, {per}" if st == "-" else None)
ax[0].set_xlabel("lead (days)"); ax[0].set_ylabel("level RMSE (cm)"); ax[0].legend(frameon=False, fontsize=7)
y = pd.Timestamp("2025-01-01"); dd = h.index[(h.index >= y) & (h.index < "2026-01-01")]; res, _ = simulate(b1["practice"][0], b1["practice"][1], dd[:-6], 5)
ax[1].plot(dd, h.reindex(dd), "k", lw=1, label="observed"); ax[1].plot(dd[:-6] + pd.Timedelta(days=5), res[5], color="#d1700f", lw=.9, label="rule, 5 days ahead"); ax[1].plot(dd, target_fn(DOC)(dd), color="g", lw=.8, label="regulation target")
ax[1].axhline(372.30, color="r", ls=":", lw=.7); ax[1].axhline(371.70, color="r", ls=":", lw=.7); ax[1].legend(frameon=False, fontsize=7); ax[1].set_ylabel("level (m), 2025")
fig.savefig(ROOT / "figures/leman_rule.png", dpi=130); print("saved")
