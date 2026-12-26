"""Hallwilersee water balance with the measured outflow (Aabach at Seengen, FG_0347, Aargau hydrometry).

The generic balance (src/lake_balance_all.py) has no outflow observation for the Hallwilersee. The Aabach gauge at Seengen (146.8 km2, 2008-) is the lake outflow
(regulated at the Hallwyl weir), so R_obs = A dh/dt + Qout + (E - P) A can be compared with R_hat (gauged tributaries + model A) as for the other lakes.
Reads data/Level2/lake_balance_daily_v6.csv (level, dV/dt, P, E, R_hat) and data/Level2/ag_hydrometrie/FG_0347_Seengen_Q_daily.csv.
Writes data/Level2/lake_balance_hallwilersee.csv (daily) and figures/lake_balance_hallwilersee.png. Run from the project root.
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent.parent
b = pd.read_csv(ROOT / "data/Level2/lake_balance_daily_v6.csv", parse_dates=["date"]); b = b[b.lake == "Hallwilersee"].set_index("date")
q = pd.read_csv(ROOT / "data/Level2/ag_hydrometrie/FG_0347_Seengen_Q_daily.csv", index_col=0, parse_dates=True).value
d = pd.DataFrame({"level_m": b.level_m, "dVdt": b.dVdt, "P_lake": b.P_lake, "E_lake": b.E_lake, "R_hat": b.R_hat, "qout_seengen": q.reindex(b.index)})
d["R_obs"] = d.dVdt + d.qout_seengen + (d.E_lake - d.P_lake)
d["qout_reconstructed"] = b.qout_reconstructed
d.to_csv(ROOT / "data/Level2/lake_balance_hallwilersee.csv", float_format="%.3f")
ok = d.dropna(subset=["R_obs", "R_hat"]); w = ok[["R_obs", "R_hat"]].resample("W").mean().dropna()
nse = 1 - ((w.R_obs - w.R_hat) ** 2).sum() / ((w.R_obs - w.R_obs.mean()) ** 2).sum()
print(f"Hallwilersee: {len(w)} weeks {w.index.min().date()}-{w.index.max().date()}; R_obs mean {w.R_obs.mean():.2f} R_hat mean {w.R_hat.mean():.2f} m3/s; bias {100*(w.R_hat.mean()/w.R_obs.mean()-1):.0f} %; NSE weekly {nse:.2f}; corr {w.corr().iloc[0,1]:.2f}")
r = d.dropna(subset=["qout_seengen", "qout_reconstructed"]); rw = r[["qout_seengen", "qout_reconstructed"]].resample("W").mean().dropna()
print(f"reconstructed outflow vs Seengen: corr {rw.corr().iloc[0,1]:.2f}, mean {rw.qout_reconstructed.mean():.2f} vs {rw.qout_seengen.mean():.2f}; lake area {b.P_lake.mean():.2f} (P mean m3/s)")
print("Seengen Q min/5%/median/mean/95%:", q.quantile([0, .05, .5]).round(2).tolist(), round(q.mean(), 2), round(q.quantile(.95), 2))
fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
ax[0].plot(w.index, w.R_obs, lw=.7, label="balance with Seengen outflow"); ax[0].plot(w.index, w.R_hat, lw=.7, label="gauged + model A"); ax[0].set_ylabel("inflow (m$^3$/s)"); ax[0].legend(fontsize=8); ax[0].set_title(f"Hallwilersee, weekly, NSE {nse:.2f}")
ax[1].plot(rw.index, rw.qout_seengen, lw=.7, label="Aabach Seengen (measured)"); ax[1].plot(rw.index, rw.qout_reconstructed, lw=.7, label="reconstructed (previous method)"); ax[1].set_ylabel("outflow (m$^3$/s)"); ax[1].legend(fontsize=8)
fig.tight_layout(); fig.savefig(ROOT / "figures/lake_balance_hallwilersee.png", dpi=130)
