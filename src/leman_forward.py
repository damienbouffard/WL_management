"""Step 1 forward simulation of the level of Lac Léman with the observed outflow imposed.

h(t+n) = h(t) + sum_{i=1..n} (Qin_hat(i) - Qout_obs(i)) * 86400 / A
Qin_hat = Rhône Porte du Scex + c + k * (sum of 5 gauged tributaries); c and k fitted on the training period only.
This is a test of the water balance with provisional ungauged inflow; the level of the test period is used only to start each run.

Run from the project root: python src/leman_forward.py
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
from morphology import surface_area_km2

TRIBS = ["2486", "2203", "2432", "2433", "2493"]
A = surface_area_km2("Lac Léman") * 1e6
SPLIT = "2011-01-01"

d = pd.read_csv(ROOT / "data/Level2/leman_balance_daily.csv", index_col=0, parse_dates=True)
trib = pd.concat([read_station(n, "Q") for n in TRIBS], axis=1).sum(axis=1, min_count=5)
df = d[["h", "Qout", "Q_rhone", "Qnet"]].join(trib.rename("trib")).dropna(subset=["Qout", "Q_rhone", "trib", "h"])
df = df.asfreq("D")

# fit c, k on weekly means of the training period (levels of the test period are not used)
w = (df["Qnet"] - df["Q_rhone"]).rename("resid").to_frame().join(df["trib"]).resample("W").mean().dropna()
wt = w[w.index < SPLIT]
k, c = np.polyfit(wt["trib"], wt["resid"], 1)
print(f"fit on {wt.index[0].date()}..{wt.index[-1].date()}: residual = {c:.1f} + {k:.2f} * tributaries")
df["Qin_hat"] = df["Q_rhone"] + c + k * df["trib"]

h0 = df["h"].rolling(3, center=True, min_periods=2).mean()    # start level: 3-day mean (less seiche noise)
dh = (df["Qin_hat"] - df["Qout"]) * 86400.0 / A               # daily level change (m)
test = df.index[df.index >= SPLIT]
rows = []
for n in (1, 3, 7, 14, 30):
    sim = h0 + dh.shift(-1).rolling(n).sum().shift(-(n - 1))  # sum of dh over days t+1..t+n
    obs = df["h"].shift(-n)
    e = (sim.loc[test] - obs.loc[test]).dropna()  # simulated level minus observed level
    pers = (obs.loc[test] - h0.loc[test]).dropna()                                              # persistence error = obs change
    rows.append((n, np.sqrt((e**2).mean()) * 100, e.mean() * 100, np.sqrt((pers**2).mean()) * 100))
print("\nhorizon  RMSE(balance)  bias   RMSE(persistence)   [cm, error on the level, test 2011-2026]")
for n, a, b, p in rows: print(f"{n:5d} d  {a:9.1f}  {b:+7.1f}  {p:12.1f}")

# free run from the observed level 14 days before each flood peak
fig, ax = plt.subplots(2, 1, figsize=(11, 7))
for a_, (lo, hi) in zip(ax, [("2021-06-01", "2021-08-15"), ("2024-05-15", "2024-08-15")]):
    o = df.loc[lo:hi, "h"]
    pk = o.idxmax(); st = pk - pd.Timedelta(days=14)
    cum = dh.loc[st + pd.Timedelta(days=1):hi].cumsum() + h0.loc[st]
    a_.plot(o.index, o, "k", lw=1, label="Observed level")
    a_.plot(cum.index, cum, lw=1.2, label=f"Simulated from {st.date()}")
    a_.axvline(st, color="grey", ls=":"); a_.set_ylabel("Level (m a.s.l.)"); a_.legend(fontsize=8)
    n_ = min(14, (cum.index[-1] - st).days)
    print(f"peak {pk.date()}: observed {o.max():.2f}, simulated at the peak date {cum.loc[pk]:.2f} (started {st.date()} at {h0.loc[st]:.2f})")
fig.tight_layout(); fig.savefig(ROOT / "figures/leman_forward_simulation.png", dpi=150)
