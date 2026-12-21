"""Step 1 water balance of Lac Léman: impose observed outflow, close the balance, compare with the Rhône inflow.

Run from the project root:  python src/leman_balance.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from water_balance import read_station, net_inflow, ROOT
from morphology import surface_area_km2

A = surface_area_km2("Lac Léman") * 1e6  # m2, area at the surface
level = pd.concat([read_station(n, "W") for n in ("2026", "2027", "2028")], axis=1).mean(axis=1).rename("h")
qout = read_station("2606", "Q")          # Rhône - Genève, Halle de l'Ile (outflow)
qrh = read_station("2009", "Q")           # Rhône - Porte du Scex (main inflow)

df = pd.concat([level, qout.rename("Qout"), qrh.rename("Q_rhone")], axis=1).dropna()
df["Qnet"] = net_inflow(df["h"], df["Qout"], A)
df = df.dropna()
print(f"Area {A/1e6:.1f} km2, {len(df)} days, {df.index[0].date()} to {df.index[-1].date()}")

# Rhône travel time to the lake: lag maximizing the correlation of Qnet with Q_rhone (monthly means removed)
lags = range(-2, 4)
cc = {k: df["Qnet"].corr(df["Q_rhone"].shift(k)) for k in lags}
best = max(cc, key=cc.get)
print("correlation Qnet vs Rhône at lag (days):", {k: round(v, 3) for k, v in cc.items()}, "-> best", best)

df["Q_rhone_l"] = df["Q_rhone"].shift(best)
ann = df[["Qout", "Q_rhone_l", "Qnet"]].resample("YS").mean()
ann["share_rhone"] = ann["Q_rhone_l"] / ann["Qnet"]
print(ann.round(1).tail(8))
print("mean 1970-2025: Qout %.1f, Qnet %.1f, Rhône %.1f m3/s, Rhône share %.2f" % (
    df["Qout"].mean(), df["Qnet"].mean(), df["Q_rhone"].mean(), df["Q_rhone"].mean() / df["Qnet"].mean()))
print("mean Qnet - Qout (storage trend + P-E + ungauged error): %.2f m3/s" % (df["Qnet"].mean() - df["Qout"].mean()))

# Residual: Qnet - Rhône (= ungauged tributaries + P - E + measurement error)
df["resid"] = df["Qnet"] - df["Q_rhone_l"]
mon = df["resid"].groupby(df.index.month).mean()
print("mean residual by month (m3/s):", mon.round(1).to_dict())

out = ROOT / "data/Level2/leman_balance_daily.csv"
df.to_csv(out, float_format="%.4f")

fig, ax = plt.subplots(3, 1, figsize=(11, 9))
d = df.loc["2018":"2025"]
ax[0].plot(d.index, d["h"], lw=0.8); ax[0].set_ylabel("Level (m a.s.l.)")
ax[1].plot(d.index, d["Qout"], label="Outflow Geneva (obs.)", lw=0.8)
ax[1].plot(d.index, d["Q_rhone_l"], label="Rhône Porte du Scex (lagged)", lw=0.8)
ax[1].plot(d.index, d["Qnet"].rolling(7, center=True).mean(), label="Net inflow from balance (7 d mean)", lw=0.8)
ax[1].set_ylabel("Discharge (m$^3$ s$^{-1}$)"); ax[1].legend(ncol=3, fontsize=8)
m = df[["Q_rhone_l", "Qnet"]].dropna().resample("MS").mean()
ax[2].scatter(m["Q_rhone_l"], m["Qnet"], s=6, alpha=0.5)
lim = [0, max(m.max())]; ax[2].plot(lim, lim, "k--", lw=0.8)
ax[2].set_xlabel("Rhône Porte du Scex, monthly mean (m$^3$ s$^{-1}$)"); ax[2].set_ylabel("Net inflow, monthly (m$^3$ s$^{-1}$)")
fig.tight_layout(); fig.savefig(ROOT / "figures/leman_water_balance.png", dpi=150)
