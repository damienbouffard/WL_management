"""Apply the regional model v4 to every BAFU catchment of data/Level2/national (natural daily discharge, 1999 to the last forcing day).

Step 1 computes the band-snow / ice / PET arrays (regional_features_v4.physics) for all catchments and stores them in data/Level2/national/v4/.
Step 2 builds the features of each catchment (v3 features + v4 physics + descriptors) and predicts. The result is the discharge a river would have
without lakes, diversions or hydropower. Output: data/Level2/national/q_sim_v4.npy (m3/s, float32, days x catchments).
Run from the project root: python src/national_predict_v4.py
"""
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from regional_features import all_features
from regional_features_v4 import BANDS, feature_frame, physics

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
N = ROOT / "data/Level2/national"; V4 = N / "v4"; V4.mkdir(exist_ok=True)
ids = pd.read_csv(N / "ids.csv"); dates = pd.DatetimeIndex(pd.read_csv(N / "dates.csv")["date"])
rain, tabs, swe, melt, winp = (np.load(N / f"{k}.npy", mmap_mode="r") for k in ("rain", "tabs", "swe", "melt", "winp"))
ez = pd.read_csv(ROOT / "data/Level1/catchments/ezg_all_static.csv").set_index("EZGNR")
model = lgb.Booster(model_file=str(ROOT / "data/Level2/models/regional_v4.txt"))
feats = pd.read_csv(ROOT / "data/Level2/models/regional_v4_features.csv", header=None)[0].tolist()
PH = ["Wb", "swe", "melt", "ice", "pet"]
STATIC = [c for c in feats if c in ez.columns or c == "rain_mean_annual_mm"]
if not all((V4 / f"{k}.npy").exists() for k in PH):
    gg = gpd.read_file(ROOT / "data/Level1/catchments/ezg_all.gpkg").set_index("EZGNR").loc[ids.EZGNR]
    lat = 46.951 + (gg.geometry.centroid.y.to_numpy() - 1200000) / 111194.0
    r = ez.loc[ids.EZGNR]
    ph = physics(np.asarray(tabs, np.float32), np.asarray(rain, np.float32), r.mean_z.to_numpy(float), r[BANDS].to_numpy(float), lat, dates.dayofyear.to_numpy())
    for k in PH:
        np.save(V4 / f"{k}.npy", ph[k])
    del ph
phs = {k: np.load(V4 / f"{k}.npy", mmap_mode="r") for k in PH}
Q = np.full(rain.shape, np.nan, np.float32)


def predict_one(j):
    """Features and predicted discharge (m3/s) of catchment j, computed inside the worker so that only a vector travels between processes."""
    p = pd.Series(np.asarray(rain[:, j]), index=dates); t = pd.Series(np.asarray(tabs[:, j]), index=dates)
    sn = pd.DataFrame({"swe_mm": np.asarray(swe[:, j]), "melt_mm": np.asarray(melt[:, j]), "water_input_mm": np.asarray(winp[:, j])}, index=dates)
    f = all_features(p, t, sn).join(feature_frame(dates, p, t, {k: np.asarray(phs[k][:, j]) for k in PH}))
    f["P"] = f["P0"]
    row = ez.loc[ids.EZGNR[j]]
    for c in STATIC:
        f[c] = p.mean() * 365.25 if c == "rain_mean_annual_mm" else row[c]
    X = f[feats].to_numpy(np.float32)
    y = np.clip(model.predict(X, num_threads=1), 0, None) ** 2
    y[np.isnan(X[:, feats.index("Psum90")]) | np.isnan(X[:, feats.index("bWsum60")])] = np.nan
    return (y * ids.area_km2.iloc[j] / 86.4).astype(np.float32)


if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool(4) as pool:
        for a, y in enumerate(pool.imap(predict_one, range(len(ids)), chunksize=8)):
            Q[:, a] = y
            if a % 500 == 0:
                print(a, "/", len(ids), flush=True)
    np.save(N / "q_sim_v4.npy", Q)
    print("done", Q.shape)
