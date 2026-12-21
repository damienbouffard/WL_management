"""Quick test (not the final method): how much of the Léman residual do the 5 gauged small tributaries explain?

Net inflow (from the balance) = Rhône Porte du Scex + residual. Compare, on a test period, three estimates of the residual:
  M0 monthly climatology of the residual
  M1 k * (sum of 5 gauged tributaries), k fitted on the training period
  M2 M1 + monthly climatology of what M1 leaves
Run from the project root: python src/leman_ungauged_test.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from water_balance import read_station, ROOT

TRIBS = {"2486": "Veveyse", "2203": "Grande Eau", "2432": "Venoge", "2433": "Aubonne", "2493": "Promenthouse"}
d = pd.read_csv(ROOT / "data/Level2/leman_balance_daily.csv", index_col=0, parse_dates=True)
q = pd.concat({n: read_station(n, "Q") for n in TRIBS}, axis=1)
print("tributary Q record:", {TRIBS[n]: (q[n].first_valid_index().date(), q[n].last_valid_index().date()) for n in TRIBS})

df = d[["Qnet", "Q_rhone"]].join(q).dropna()
df["trib"] = df[list(TRIBS)].sum(axis=1)
df["resid"] = df["Qnet"] - df["Q_rhone"]
# weekly means reduce the level noise (1 cm = 34 m3/s per day)
w = df[["resid", "trib", "Qnet", "Q_rhone"]].resample("W").mean().dropna()
split = "2011-01-01"
tr, te = w[w.index < split], w[w.index >= split]
print(f"train {tr.index[0].date()}..{tr.index[-1].date()} ({len(tr)} weeks), test {te.index[0].date()}..{te.index[-1].date()} ({len(te)} weeks)")

clim = tr["resid"].groupby(tr.index.isocalendar().week.clip(upper=52)).mean()
def wk(ix): return ix.isocalendar().week.clip(upper=52)
k = (tr["trib"] * tr["resid"]).sum() / (tr["trib"] ** 2).sum()
m0 = wk(te.index).map(clim).to_numpy()
m1 = k * te["trib"].to_numpy()
r1 = (tr["resid"] - k * tr["trib"]).groupby(wk(tr.index)).mean()
m2 = m1 + wk(te.index).map(r1).to_numpy()
print(f"k = {k:.2f} (residual per m3/s of the 5 tributaries); mean resid {te['resid'].mean():.1f}, mean 5 tributaries {te['trib'].mean():.1f} m3/s")
res = {}
for name, m in [("M0 seasonal climatology", m0), ("M1 k * tributaries", m1), ("M2 M1 + seasonal", m2)]:
    e = te["resid"].to_numpy() - m
    res[name] = m
    nse = 1 - (e ** 2).sum() / ((te["resid"] - te["resid"].mean()) ** 2).sum()
    print(f"{name:26s} RMSE {np.sqrt((e**2).mean()):5.1f} m3/s  bias {e.mean():+5.1f}  R2/NSE {nse:5.2f}  corr {np.corrcoef(te['resid'], m)[0,1]:.2f}")

fig, ax = plt.subplots(2, 1, figsize=(11, 7))
ax[0].plot(te.index, te["resid"], "k", lw=1, label="Residual (balance - Rhône)")
for n, m in res.items(): ax[0].plot(te.index, m, lw=0.8, label=n)
ax[0].set_ylabel("Weekly mean (m$^3$ s$^{-1}$)"); ax[0].legend(fontsize=8, ncol=2)
ax[1].scatter(te["trib"], te["resid"], s=8, alpha=0.6); ax[1].set_xlabel("Sum of 5 gauged tributaries (m$^3$ s$^{-1}$)"); ax[1].set_ylabel("Residual (m$^3$ s$^{-1}$)")
fig.tight_layout(); fig.savefig(ROOT / "figures/leman_ungauged_test.png", dpi=150)
