"""Value of the last measurement when the station is measured every k days (k = 1 ... 14).

Model: calibrated regional model (column `cal` of data/Level2/q_v5/cv_predictions.csv). On day t the last available measurement (day t0 < t) gives the
log residual r0 = ln(Q+e) - ln(cal+e), carried forward as rho^(t-t0) x r0 (as in src/forecast_chain.py). Measurements are thinned to one every k days
(all k phases are tried and averaged). rho is chosen on 2024-01 to 2025-06 and the scores are those of 2025-07 to 2026-11 (140 stations, median NSE).
Benchmark: persistence of the same thinned measurements. Output: data/Level2/q_v6/assimilation_spacing_2026-12-25.csv, figures/assimilation_spacing.png
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
d = pd.read_csv(ROOT / "data/Level2/q_v5/cv_predictions.csv", parse_dates=["date"])
KS = [1, 2, 3, 5, 7, 10, 14]; RHOS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
FIT = ("2024-01-01", "2025-06-30"); TEST = ("2025-07-01", "2026-11-30")


def nse(o, m):
    ok = ~(np.isnan(o) | np.isnan(m))
    return 1 - ((o[ok] - m[ok]) ** 2).sum() / ((o[ok] - o[ok].mean()) ** 2).sum()


res = {}   # (k, rho, period) -> list of station nse (averaged over phases); also 'cal' and 'pers'
for s, g in d.groupby("station"):
    g = g.sort_values("date").set_index("date").asfreq("D")
    if g.Q.loc["2024-01-01":].notna().sum() < 400:
        continue
    e = 0.01 * g.Q.loc[:"2023-12-31"].mean(); Q = g.Q.to_numpy(); C = g.cal.to_numpy(); n = len(g); idx = np.arange(n)
    r = np.log(Q + e) - np.log(C + e)
    per = {nm: ((g.index >= a) & (g.index <= b)) for nm, (a, b) in (("fit", FIT), ("test", TEST))}
    for nm, m in per.items():
        res.setdefault(("cal", 0, nm), {})[s] = nse(Q[m], C[m])
    for k in KS:
        acc = {}
        for ph in range(k):
            avail = (idx % k == ph) & ~np.isnan(Q)
            last = pd.Series(np.where(avail, idx, np.nan)).ffill().shift(1).to_numpy()   # last measurement strictly before day t
            lag = idx - last; r0 = pd.Series(np.where(avail, r, np.nan)).ffill().shift(1).to_numpy()
            pers = pd.Series(np.where(avail, Q, np.nan)).ffill().shift(1).to_numpy()
            for nm, m in per.items():
                acc.setdefault(("pers", 0, nm), []).append(nse(Q[m], pers[m]))
                for rho in RHOS:
                    q = np.maximum(np.exp(np.log(C + e) + np.nan_to_num(rho ** lag * r0)) - e, 0)
                    acc.setdefault((rho, nm), []).append(nse(Q[m], q[m]))
        for key, v in acc.items():
            kk = ("pers", k, key[2]) if key[0] == "pers" else (key[0], k, key[1])
            res.setdefault(kk, {})[s] = np.nanmean(v)
rows = []
for k in KS:
    sc = {rho: np.nanmedian(list(res[(rho, k, "fit")].values())) for rho in RHOS}; best = max(sc, key=sc.get)
    rows.append(dict(spacing_days=k, best_rho=best, nse_test_best_rho=np.nanmedian(list(res[(best, k, "test")].values())),
                     nse_test_rho08=np.nanmedian(list(res[(0.8, k, "test")].values())),
                     nse_test_persistence=np.nanmedian(list(res[("pers", k, "test")].values())),
                     nse_test_calibrated_only=np.nanmedian(list(res[("cal", 0, "test")].values()))))
R = pd.DataFrame(rows).round(3); R.to_csv(ROOT / "data/Level2/q_v6/assimilation_spacing_2026-12-25.csv", index=False); print(R.to_string())
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(R.spacing_days, R.nse_test_best_rho, "o-", color="#2e7d32", label="calibrated + last measurement (best rho)")
ax.plot(R.spacing_days, R.nse_test_rho08, "s--", color="#1b6ca8", label="same with rho = 0.8")
ax.plot(R.spacing_days, R.nse_test_persistence, "^-", color="#c0392b", label="persistence of the last measurement")
ax.axhline(R.nse_test_calibrated_only.iloc[0], color="#555", ls=":", label="calibrated, no measurement")
ax.set_xlabel("one measurement every k days"); ax.set_ylabel("NSE, median of 140 stations"); ax.set_xticks(KS); ax.grid(alpha=0.25); ax.legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(ROOT / "figures/assimilation_spacing.png", dpi=150)
