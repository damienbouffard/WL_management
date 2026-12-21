"""Catchment-mean daily air temperature (TabsD, deg C) for every station catchment, plus a simple degree-day snow model.

Input : data/Level1/catchments/station_catchments.gpkg, data/Level0/meteoswiss_tabsd/*.nc, data/Level2/catchment_rain_daily.csv
Output: data/Level2/catchment_tabs_daily.csv   (date x station, deg C)
        data/Level2/catchment_snow_daily.csv   (long: station, date, swe_mm, melt_mm, water_input_mm)
Snow model (lumped, one value per catchment): precipitation is snow below 0 deg C, rain above 2 deg C, linear in between;
melt = 3 mm per deg C per day above 0 deg C, limited by the snow store. Initial snow store is zero on 2014-01-01 (spin-up: the first
months of 2014 underestimate snow at high altitude).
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
DDF = 3.0  # mm / deg C / day

files = sorted(glob.glob(str(ROOT / "data/Level0/meteoswiss_tabsd/*.nc")))
g0 = xr.open_dataset(files[0])
xx, yy = np.meshgrid(g0["E"].values, g0["N"].values)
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

ser = {k: [] for k in masks}
dates = []
for f in files:
    a = xr.open_dataset(f)
    v = a["TabsD"].values
    dates.append(a["time"].values)
    for k, m in masks.items():
        ser[k].append(np.nanmean(v[:, m], axis=1) if m.sum() else np.full(v.shape[0], np.nan))
    print(Path(f).name[-34:-3], flush=True)
T = pd.DataFrame({k: np.concatenate(v) for k, v in ser.items()}, index=pd.DatetimeIndex(np.concatenate(dates), name="date"))
T.to_csv(ROOT / "data/Level2/catchment_tabs_daily.csv", float_format="%.2f")

P = pd.read_csv(ROOT / "data/Level2/catchment_rain_daily.csv", index_col=0, parse_dates=True).reindex(T.index)
rows = []
for k in T.columns:
    t, p = T[k].to_numpy(), P[k].to_numpy()
    swe, out = 0.0, []
    for i in range(len(t)):
        if np.isnan(t[i]) or np.isnan(p[i]):
            out.append((np.nan, np.nan, np.nan)); continue
        fs = min(max((2.0 - t[i]) / 2.0, 0.0), 1.0)
        swe += p[i] * fs
        melt = min(swe, DDF * max(t[i], 0.0))
        swe -= melt
        out.append((swe, melt, p[i] * (1 - fs) + melt))
    d = pd.DataFrame(out, columns=["swe_mm", "melt_mm", "water_input_mm"], index=T.index)
    d.insert(0, "station", k)
    rows.append(d.reset_index())
pd.concat(rows).to_csv(ROOT / "data/Level2/catchment_snow_daily.csv", index=False, float_format="%.2f")
print("mean annual T of catchments (deg C): quantiles", T.mean().quantile([0.05, 0.5, 0.95]).round(1).to_dict())
