"""First look at operating practice of the regulated lakes from BAFU daily series (1970-2025).

For each lake with a verified outflow station:
  - realistic maximum outflow: upper envelope of the observed outflow as a function of lake level (p99 and max per level class),
  - seasonal level curve (median and 10-90 % band by day of year),
  - anticipation signature: composite of outflow and level around the annual level peaks of the largest floods.
Outputs: data/Level2/lake_outflow_envelope.csv, data/Level2/lake_seasonal_level.csv, data/Level2/lake_peak_composites.csv,
         figures/lake_outflow_envelope.png, figures/lake_peak_composites.png
"""
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from water_balance import read_station

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
# lake: (level stations, outflow station, outflow station verified in BAFU fact sheet)
LAKES = {
    "Léman": ([2026, 2027, 2028], 2606),
    "Bielersee": ([2208], 2029),
    "Thunersee": ([2093], 2030),
    "Brienzersee": ([2023], 2457),
    "Vierwaldstättersee": ([2207, 2025], 2152),
    "Zugersee": ([2017], 2477),
    "Zürichsee": ([2209], 2099),
    "Lago di Lugano": ([2021, 2101], 2167),
}
lev, out = {}, {}
for lake, (ls, o) in LAKES.items():
    try:
        L = pd.concat([read_station(s, "W") for s in ls], axis=1).mean(axis=1)
        Q = read_station(o, "Q")
    except FileNotFoundError as e:
        print("missing", lake, e); continue
    lev[lake], out[lake] = L.dropna(), Q.dropna()

env, seas, comp = [], [], []
for lake in lev:
    d = pd.concat([lev[lake].rename("h"), out[lake].rename("q")], axis=1).dropna()
    d = d[d.index >= "1970-01-01"]
    d["cls"] = pd.qcut(d["h"], 20, duplicates="drop")
    g = d.groupby("cls", observed=True).agg(h=("h", "median"), q_med=("q", "median"), q_p99=("q", lambda x: x.quantile(0.99)), q_max=("q", "max"), n=("q", "size"))
    g["lake"] = lake; env.append(g.reset_index(drop=True))
    print(f"{lake:20s} {d.index.min().date()}..{d.index.max().date()}  Q mean {d.q.mean():6.1f}  p99 {d.q.quantile(.99):6.1f}  p99.9 {d.q.quantile(.999):6.1f}  max {d.q.max():6.1f} ({d.q.idxmax().date()})")
    doy = pd.Series(np.minimum(d.index.dayofyear, 365), index=d.index)
    s = d["h"].groupby(doy).quantile([0.1, 0.5, 0.9]).unstack(); s.columns = ["h_p10", "h_p50", "h_p90"]; s["lake"] = lake
    seas.append(s.reset_index(names="doy"))
    # flood composites: annual maxima of level, keep the strongest quartile of years, and use the outflow anomaly vs same-doy median
    qa = d["q"] - d["q"].groupby(doy).transform("median"); ha = d["h"] - d["h"].groupby(doy).transform("median")
    pk = d["h"].groupby(d.index.year).idxmax()
    thr = d["h"].loc[pk].quantile(0.6)
    pk = [p for p in pk if d.loc[p, "h"] >= thr and p.year > 1970 and (p - pd.Timedelta(days=14)) in d.index]
    for k in range(-14, 8):
        idx = [p + pd.Timedelta(days=k) for p in pk]; idx = [i for i in idx if i in d.index]
        comp.append(dict(lake=lake, k=k, n=len(idx), q_anom=qa.loc[idx].mean(), h_anom=ha.loc[idx].mean(), q=d.loc[idx, "q"].mean(), h=d.loc[idx, "h"].mean()))
env = pd.concat(env); seas = pd.concat(seas); comp = pd.DataFrame(comp)
(ROOT / "data/Level2").mkdir(exist_ok=True)
env.round(3).to_csv(ROOT / "data/Level2/lake_outflow_envelope.csv", index=False)
seas.round(3).to_csv(ROOT / "data/Level2/lake_seasonal_level.csv", index=False)
comp.round(3).to_csv(ROOT / "data/Level2/lake_peak_composites.csv", index=False)

fig, axs = plt.subplots(2, 4, figsize=(16, 7))
for ax, lake in zip(axs.flat, lev):
    d = pd.concat([lev[lake].rename("h"), out[lake].rename("q")], axis=1).dropna()
    ax.scatter(d.h, d.q, s=1, alpha=0.15, color="0.5")
    e = env[env.lake == lake]
    ax.plot(e.h, e.q_p99, color="C1", label="p99 per level class"); ax.plot(e.h, e.q_max, color="C3", lw=0.8, label="max")
    ax.set_title(lake); ax.set_xlabel("Level (m a.s.l.)"); ax.set_ylabel("Outflow (m³/s)")
axs.flat[0].legend(fontsize=8)
fig.suptitle("Observed outflow vs lake level, 1970-2025 (the upper envelope is the realistic maximum outflow)")
fig.tight_layout(); fig.savefig(ROOT / "figures/lake_outflow_envelope.png", dpi=130)

fig, axs = plt.subplots(2, 4, figsize=(16, 7), sharex=True)
for ax, lake in zip(axs.flat, lev):
    c = comp[comp.lake == lake]
    ax.plot(c.k, c.q_anom, color="C0", label="outflow anomaly (m³/s)"); ax.axvline(0, color="k", lw=0.5); ax.axhline(0, color="k", lw=0.5)
    a2 = ax.twinx(); a2.plot(c.k, c.h_anom * 100, color="C3", label="level anomaly (cm)")
    ax.set_title(f"{lake} (n={int(c.n.max())} floods)"); ax.set_xlabel("Days from level peak")
axs.flat[0].legend(loc="upper left", fontsize=8)
fig.suptitle("Composite around the annual level peaks (strongest 40 % of years): outflow and level anomalies vs same day of year")
fig.tight_layout(); fig.savefig(ROOT / "figures/lake_peak_composites.png", dpi=130)
