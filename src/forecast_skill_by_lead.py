"""Skill of the archived forecasts by lead time (days after the run date) at the BAFU stations of data/Level2/forecast/forecast_YYYYMMDD00.csv, against the daily observations
(data/Level0/bafu + bafu_recent). Scores: median absolute relative error of the control (q_ctrl, with the last-observation correction) and of the ensemble median (q50), share of
observations inside the ensemble range q10-q90. Rerun as the archive grows; with fewer than ~60 runs the numbers are only a check of the chain.
Output: data/Level2/forecast/skill_by_lead_<date>.csv. Run from the project root."""
import sys, datetime
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from water_balance import read_station  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
F = ROOT / "data/Level2/forecast"; obs = {}; rows = []
for f in sorted(F.glob("forecast_20??????00.csv")):
    run = pd.Timestamp(f.stem.split("_")[1][:8]); d = pd.read_csv(f, dtype={"station": str}, parse_dates=["date"])
    for s, g in d.groupby("station"):
        if s not in obs:
            try: obs[s] = read_station(s, "Q")
            except FileNotFoundError: obs[s] = pd.Series(dtype=float)
        o = obs[s].reindex(g.date.dt.normalize().to_numpy())
        for (_, r), v in zip(g.iterrows(), o.to_numpy()):
            if np.isfinite(v) and v > 0: rows.append(dict(run=run, station=s, lead=(r.date.normalize() - run).days, obs=v, ctrl=r.q_ctrl, q50=r.q50, q10=r.q10, q90=r.q90))
R = pd.DataFrame(rows)
S = R.groupby("lead").apply(lambda g: pd.Series(dict(n=len(g), n_runs=g.run.nunique(), mare_ctrl=(np.abs(g.ctrl - g.obs) / g.obs).median(), mare_q50=(np.abs(g.q50 - g.obs) / g.obs).median(), inside_q10_q90=((g.obs >= g.q10) & (g.obs <= g.q90)).mean())))
S.round(3).to_csv(F / f"skill_by_lead_{datetime.date.today().isoformat()}.csv"); print(S.round(3).to_string())
