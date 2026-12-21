"""Catchment-mean daily rain, temperature and snow-model output for ALL BAFU catchments of at least MIN_AREA km2, 1999-2025.

Uses a sparse cell-to-catchment matrix (a cell belongs to a catchment if its centre lies inside; catchments without any cell centre
take the cell nearest to their centroid). NaN cells (outside Switzerland) are ignored in the mean ('cover' = share of valid cells).
Snow: same degree-day model as catchment_temp.py, vectorised over catchments.
Output in data/Level2/national/: ids.csv (EZGNR, area, cover), dates.csv, rain.npy, tabs.npy, swe.npy, melt.npy, winp.npy (float32, days x catchments)
Run from the project root: python src/national_forcing.py
"""
import glob
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import scipy.sparse as sp
import shapely
import xarray as xr

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/Level2/national"; OUT.mkdir(exist_ok=True)
MIN_AREA = 5.0
DDF = 3.0

g = gpd.read_file(ROOT / "data/Level1/catchments/ezg_all.gpkg")
g = g[g.area_km2 >= MIN_AREA].reset_index(drop=True)
print(len(g), "catchments >= ", MIN_AREA, "km2", flush=True)


def build_matrix(nc, var):
    ds = xr.open_dataset(nc)
    E, N = ds["E"].values, ds["N"].values
    xx, yy = np.meshgrid(E, N)
    flat_x, flat_y = xx.ravel(), yy.ravel()
    rows, cols = [], []
    for i, geom in enumerate(g.geometry):
        x0, y0, x1, y1 = geom.bounds
        sel = np.where((flat_x >= x0 - 1000) & (flat_x <= x1 + 1000) & (flat_y >= y0 - 1000) & (flat_y <= y1 + 1000))[0]
        ins = sel[shapely.contains_xy(geom, flat_x[sel], flat_y[sel])] if len(sel) else sel
        if len(ins) == 0:
            c = geom.centroid
            ins = np.array([np.argmin((flat_x - c.x) ** 2 + (flat_y - c.y) ** 2)])
        rows += [i] * len(ins); cols += ins.tolist()
    M = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(g), flat_x.size))
    return M, ds[var].shape[1:]


def aggregate(pattern, var):
    files = sorted(glob.glob(str(ROOT / pattern)))
    M, shp = build_matrix(files[0], var)
    out, cover, dates = [], None, []
    for f in files:
        a = xr.open_dataset(f)[var]
        v = a.values.reshape(a.shape[0], -1).astype(np.float32)  # days x cells
        ok = np.isfinite(v)
        num = M @ np.nan_to_num(v).T          # catchments x days
        den = M @ ok.T.astype(np.float32)
        out.append((num / np.where(den > 0, den, np.nan)).T.astype(np.float32))
        if cover is None:
            cover = (den[:, 0] / np.asarray(M.sum(axis=1)).ravel())
        dates.append(a["time"].values)
        print(var, Path(f).name[-34:-3], flush=True)
    return np.concatenate(out), np.concatenate(dates), cover


P, d1, cov = aggregate("data/Level0/meteoswiss_rhiresd/*.nc", "RhiresD")
T, d2, covT = aggregate("data/Level0/meteoswiss_tabsd/*.nc", "TabsD")
assert (d1 == d2).all()
n = len(d1)
swe = np.zeros(P.shape[1], np.float32); S = np.full(P.shape, np.nan, np.float32); Mt = S.copy(); W = S.copy()
for i in range(n):
    t, p = T[i], P[i]
    bad = np.isnan(t) | np.isnan(p)
    fs = np.clip((2.0 - t) / 2.0, 0, 1)
    sw = swe + np.where(bad, 0, p * fs)
    melt = np.minimum(sw, DDF * np.maximum(np.nan_to_num(t), 0))
    swe = np.where(bad, swe, sw - melt)
    S[i], Mt[i], W[i] = np.where(bad, np.nan, swe), np.where(bad, np.nan, melt), np.where(bad, np.nan, p * (1 - fs) + melt)
for name, arr in (("rain", P), ("tabs", T), ("swe", S), ("melt", Mt), ("winp", W)):
    np.save(OUT / f"{name}.npy", arr)
pd.DataFrame({"date": pd.DatetimeIndex(d1)}).to_csv(OUT / "dates.csv", index=False)
ids = g[["EZGNR", "area_km2"]].copy(); ids["cover_rain"] = cov; ids["cover_tabs"] = covT
ids.to_csv(OUT / "ids.csv", index=False)
print("done", P.shape, "mean annual rain (mm):", np.nanmean(P) * 365.25)
