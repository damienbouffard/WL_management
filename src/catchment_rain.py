"""Catchment-mean daily precipitation (RhiresD, mm/day) for every station catchment.

Input : data/Level1/catchments/station_catchments.gpkg (from build_catchments.py), data/Level0/meteoswiss_rhiresd/*.nc
Output: data/Level2/catchment_rain_daily.csv (date x station); cell counts and rain coverage are added to
        data/Level1/catchments/station_catchments.csv
A grid cell belongs to a catchment if its centre lies inside the polygon. RhiresD covers Switzerland only, so the mean
of a catchment that extends abroad uses the Swiss cells only; 'rain_cover' is the share of the cells with data.
"""
import glob
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import xarray as xr

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent

files = sorted(glob.glob(str(ROOT / "data/Level0/meteoswiss_rhiresd/*.nc")))
g0 = xr.open_dataset(files[0])
E, N = g0["E"].values, g0["N"].values
xx, yy = np.meshgrid(E, N)
cat = gpd.read_file(ROOT / "data/Level1/catchments/station_catchments.gpkg")

masks = {}
for _, r in cat.iterrows():
    geom = shapely.force_2d(r.geometry)
    x0, y0, x1, y1 = geom.bounds
    sel = (xx >= x0 - 1000) & (xx <= x1 + 1000) & (yy >= y0 - 1000) & (yy <= y1 + 1000)
    m = np.zeros(xx.shape, bool)
    m[sel] = shapely.contains_xy(geom, xx[sel], yy[sel])
    masks[r["station"]] = m
print(len(masks), "masks; empty:", [k for k, m in masks.items() if m.sum() == 0])

series = {k: [] for k in masks}
dates = []
cover = {}
for f in files:
    ds = xr.open_dataset(f)
    a = ds["RhiresD"].values  # (time, N, E)
    dates.append(ds["time"].values)
    for k, m in masks.items():
        if m.sum() == 0:
            series[k].append(np.full(a.shape[0], np.nan)); continue
        v = a[:, m]
        series[k].append(np.nanmean(v, axis=1))
        if k not in cover:
            cover[k] = float(np.isfinite(v[0]).mean())
    print(Path(f).name[-34:-3], flush=True)
out = pd.DataFrame({k: np.concatenate(v) for k, v in series.items()}, index=pd.DatetimeIndex(np.concatenate(dates), name="date"))
out.to_csv(ROOT / "data/Level2/catchment_rain_daily.csv", float_format="%.2f")

tab = pd.read_csv(ROOT / "data/Level1/catchments/station_catchments.csv", dtype={"station": str})
tab = tab.drop(columns=[c for c in ("n_cells", "rain_cover", "rain_mean_annual_mm") if c in tab])
tab["n_cells"] = tab["station"].map({k: int(m.sum()) for k, m in masks.items()})
tab["rain_cover"] = tab["station"].map(cover)
tab["rain_mean_annual_mm"] = tab["station"].map(out.mean() * 365.25)
tab.to_csv(ROOT / "data/Level1/catchments/station_catchments.csv", index=False, float_format="%.3f")
print(tab[["station", "label", "area_km2", "n_cells", "rain_cover", "rain_mean_annual_mm"]].describe().round(2))
