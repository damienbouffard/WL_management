"""Peak correction and flood alerts for the station forecast (applied by forecast_chain.py, or alone on a saved file).

Peak correction: discharge values of every forecast column (q_ctrl, q10, q50, q90, q_max) are multiplied by the tail ratio r(p) of the station
(src/extremes_correction.py): the median error of the annual maximum goes from -19 % to -9 % in 1999-2023 and the median peak error at flood level 2 from -21 % to -10 % in 2024-2026.
The corrected values are the columns qp_*; they give the expected SIZE of a peak. They are not used for alerts: the alert thresholds are already scaled to the model's own annual maxima
(data/Level2/max_rain/thresholds_model.csv, FOEN thresholds wl_1..wl_3 x model/observed median annual maximum), so the alerts use the uncorrected values.
Alerts (levels 2, 3, 4 of the FOEN scale, 0 = none):
  warning_ctrl  highest level whose model threshold is reached by the control run (k = 1.0: the balanced setting, F1 maximal in 1999-2023)
  watch_max     highest level whose threshold x 0.8 is reached by any member (precautionary setting: test 2024-2026 hit rate 85 / 71 / 31 % at levels 2 / 3 / 4, false alarms 62 / 68 / 82 %)
The ensemble-based alert has no hindcast: its scores come from the single-run (control) analysis.
Run: python src/flood_alerts.py RUN   (adds the columns to data/Level2/forecast/forecast_RUN.csv)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extremes_correction as EC  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
WATCH_K = 0.8


def add_columns(f):
    ratios = EC.load_station_ratios(); thr = pd.read_csv(ROOT / "data/Level2/max_rain/thresholds_model.csv", dtype={"station": str}).set_index("station")
    f = f.drop(columns=[c for c in f.columns if c.startswith("qp_") or c in ("warning_ctrl", "watch_max")]).copy()
    for c in ("q_ctrl", "q10", "q50", "q90", "q_max"):
        f["qp_" + c[2:] if c.startswith("q_") else "qp_" + c] = [float(EC.apply(np.array([v]), *ratios[s])[0]) if s in ratios else v for s, v in zip(f.station, f[c])]
    def level(s, v, k):
        if s not in thr.index:
            return np.nan
        lv = 0
        for L in (2, 3, 4):
            t = thr.loc[s, f"level{L}_model"]
            if np.isfinite(t) and v >= k * t:
                lv = L
        return lv
    f["warning_ctrl"] = [level(s, v, 1.0) for s, v in zip(f.station, f.q_ctrl)]
    f["watch_max"] = [level(s, v, WATCH_K) for s, v in zip(f.station, f.q_max)]
    return f


if __name__ == "__main__":
    run = sys.argv[1]; p = ROOT / f"data/Level2/forecast/forecast_{run}.csv"
    f = add_columns(pd.read_csv(p, dtype={"station": str})); f.to_csv(p, index=False, float_format="%.3f")
    print(run, "stations with warning:", f[f.warning_ctrl > 0].station.nunique(), " with watch:", f[f.watch_max > 0].station.nunique())
    print(f[f.watch_max > 0].groupby("station").agg(level=("watch_max", "max"), q_max=("q_max", "max"), qp_max=("qp_max", "max")).round(1).head(20))
