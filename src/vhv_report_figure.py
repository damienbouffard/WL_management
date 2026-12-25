"""Figure of the Vaud-station test (report section 5.14): per station, base model (BAFU stations only) vs model with the other Vaud stations added.
Reads data/Level2/q_v6/vhv_retrain_test1_*.csv and vhv_retrain_wt_*.csv. Output: figures/vhv_retrain.png"""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
A = pd.read_csv(ROOT / "data/Level2/q_v6/vhv_retrain_test1_2026-12-25.csv", index_col=0); T = pd.read_csv(ROOT / "data/Level2/q_v6/vhv_retrain_wt_2026-12-25.csv", index_col=0)
fig, ax = plt.subplots(1, 3, figsize=(12.5, 4.2))
for a, (x, y, t, lim) in zip(ax, [(A.nse_base, A.nse_aug, "Discharge NSE", (0.2, 0.95)), (A.nse_log_base, A.nse_log_aug, "Discharge NSE of log flow (low flows; CHB at -1.1 not shown)", (0.4, 1.0)), (T.rmse_base, T.rmse_aug, "Temperature RMSE (deg C)", (0.6, 3.3))]):
    a.plot(lim, lim, "k--", lw=0.8); a.scatter(x, y, c="#1b6ca8", s=28)
    for s in x.index:
        if min(x[s], y[s]) < lim[0] - 1e-9: continue
        a.annotate(s.replace("VHV_", ""), (x[s], y[s]), fontsize=7, xytext=(3, 2), textcoords="offset points")
    a.set_xlim(lim); a.set_ylim(lim); a.set_xlabel("BAFU stations only"); a.set_ylabel("with the other Vaud stations"); a.set_title(t, fontsize=10)
ax[0].text(0.05, 0.9, "above the line: better", transform=ax[0].transAxes, fontsize=8); ax[2].text(0.05, 0.9, "below the line: better", transform=ax[2].transAxes, fontsize=8)
fig.tight_layout(); fig.savefig(ROOT / "figures/vhv_retrain.png", dpi=140)
