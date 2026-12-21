"""Apply the regional model v3 to every BAFU catchment of data/Level2/national (natural daily discharge, 1999-2025).

The result is the discharge a river would have without lakes, diversions or hydropower: 'natural' flow at the outlet of each total
catchment. Catchments of 5-10 km2 are an extrapolation (the model is trained on stations of at least 10 km2).
Output: data/Level2/national/q_sim.npy (m3/s, float32, days x catchments), data/Level2/national/q_summary.csv
        (mean flow, Q95 and Q347-like low flow, annual maximum, per catchment)
Run from the project root: python src/national_predict.py
"""
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from regional_features import all_features

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
N = ROOT / "data/Level2/national"
ids = pd.read_csv(N / "ids.csv"); dates = pd.DatetimeIndex(pd.read_csv(N / "dates.csv")["date"])
rain, tabs, swe, melt, winp = (np.load(N / f"{k}.npy", mmap_mode="r") for k in ("rain", "tabs", "swe", "melt", "winp"))
ez = pd.read_csv(ROOT / "data/Level1/catchments/ezg_all_static.csv").set_index("EZGNR")
model = lgb.Booster(model_file=str(ROOT / "data/Level2/models/regional_v3.txt"))
feats = pd.read_csv(ROOT / "data/Level2/models/regional_v3_features.csv", header=None)[0].tolist()
STATIC = [c for c in feats if c in ez.columns or c == "rain_mean_annual_mm"]
Q = np.full(rain.shape, np.nan, np.float32)


def build(j):
    """Feature matrix (days x features, float32) of catchment j."""
    p = pd.Series(np.asarray(rain[:, j]), index=dates); t = pd.Series(np.asarray(tabs[:, j]), index=dates)
    sn = pd.DataFrame({"swe_mm": np.asarray(swe[:, j]), "melt_mm": np.asarray(melt[:, j]), "water_input_mm": np.asarray(winp[:, j])}, index=dates)
    f = all_features(p, t, sn); f["P"] = f["P0"]  # v3 was trained with the table column P (= P0)
    row = ez.loc[ids.EZGNR[j]]
    for c in STATIC:
        f[c] = p.mean() * 365.25 if c == "rain_mean_annual_mm" else row[c]
    return f[feats].to_numpy(np.float32)


if __name__ == "__main__":
    from multiprocessing import Pool
    CH = 200
    with Pool(4) as pool:
        for a in range(0, len(ids), CH):
            js = list(range(a, min(a + CH, len(ids))))
            X = np.concatenate(pool.map(build, js))
            ok = ~np.isnan(X).any(axis=1)
            y = np.full(len(X), np.nan, np.float32)
            y[ok] = np.clip(model.predict(X[ok], num_threads=4), 0, None) ** 2
            Q[:, js] = (y.reshape(len(js), len(dates)) * ids.area_km2.to_numpy()[js, None] / 86.4).T
            print(a, "/", len(ids), flush=True)
    np.save(N / "q_sim.npy", Q)
    q = pd.DataFrame(Q, index=dates)
    yr = q.groupby(q.index.year)
    summ = pd.DataFrame({"EZGNR": ids.EZGNR, "area_km2": ids.area_km2, "q_mean": q.mean().to_numpy(), "q95_low": q.quantile(0.05).to_numpy(),
                         "q347": yr.quantile(0.05).mean().to_numpy(), "annual_max_mean": yr.max().mean().to_numpy()})
    summ.to_csv(N / "q_summary.csv", index=False, float_format="%.4f")
    print(summ.describe().round(2).to_string())
