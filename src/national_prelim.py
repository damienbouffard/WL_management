"""Preliminary daily grids (RprelimD, TabsD; data/Level0/meteoswiss_prelim, from catchment_prelim.py) reduced to the 9130 national catchments.

The final grids stop on the last day of the monthly files (30 Nov 2026 in data/Level2/national/dates.csv); the preliminary daily grids fill the days after.
Same cell-to-catchment rule as national_forcing.py (cell centre inside the catchment polygon, nearest cell for catchments without any centre).
Outputs: data/Level2/national/prelim_rain.npy, prelim_tabs.npy (float32, days x catchments) and prelim_dates.csv; rewritten every run (derived data).
Run from the project root after catchment_prelim.py: python src/national_prelim.py
"""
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
N = ROOT / "data/Level2/national"; PRE = ROOT / "data/Level0/meteoswiss_prelim"
MAT = N / "prelim_matrix_{}.npz"   # RprelimD and TabsD are on different grids


def build_matrix(nc):
    ids = pd.read_csv(N / "ids.csv"); g = gpd.read_file(ROOT / "data/Level1/catchments/ezg_all.gpkg").set_index("EZGNR").loc[ids.EZGNR].reset_index()
    ds = xr.open_dataset(nc); xx, yy = np.meshgrid(ds["E"].values, ds["N"].values); fx, fy = xx.ravel(), yy.ravel(); rows, cols = [], []
    for i, geom in enumerate(g.geometry):
        geom = shapely.force_2d(geom); x0, y0, x1, y1 = geom.bounds
        sel = np.where((fx >= x0 - 1000) & (fx <= x1 + 1000) & (fy >= y0 - 1000) & (fy <= y1 + 1000))[0]
        ins = sel[shapely.contains_xy(geom, fx[sel], fy[sel])] if len(sel) else sel
        if len(ins) == 0:
            c = geom.centroid; ins = np.array([np.argmin((fx - c.x) ** 2 + (fy - c.y) ** 2)])
        rows += [i] * len(ins); cols += ins.tolist()
    return sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(g), fx.size))


def reduce(files, M):
    out, days = [], []
    for f in files:
        ds = xr.open_dataset(f); var = next(k for k in ds.data_vars if k.lower().startswith(("rprelim", "tabs"))); a = ds[var]
        v = a.values.reshape(a.shape[0], -1).astype(np.float32); ok = np.isfinite(v)
        num = M @ np.nan_to_num(v).T; den = M @ ok.T.astype(np.float32)
        out.append((num / np.where(den > 0, den, np.nan)).T.astype(np.float32)); days += list(pd.DatetimeIndex(a["time"].values).normalize())
    return np.concatenate(out), pd.DatetimeIndex(days)


def main():
    rf = sorted(PRE.glob("*rprelimd*.nc")); tf = sorted(PRE.glob("*tabsd*.nc"))
    Ms = []
    for tag, fl in (("rain", rf), ("tabs", tf)):
        m = Path(str(MAT).format(tag))
        if m.exists():
            Ms.append(sp.load_npz(m))
        else:
            Ms.append(build_matrix(fl[0])); sp.save_npz(m, Ms[-1])
    R, dr = reduce(rf, Ms[0]); T, dt = reduce(tf, Ms[1]); common = dr.intersection(dt)
    R, T = R[dr.get_indexer(common)], T[dt.get_indexer(common)]
    np.save(N / "prelim_rain.npy", R); np.save(N / "prelim_tabs.npy", T); pd.DataFrame({"date": common}).to_csv(N / "prelim_dates.csv", index=False)
    print(common.min().date(), "to", common.max().date(), R.shape, "mean rain %.2f mm/d, mean T %.1f degC" % (np.nanmean(R), np.nanmean(T)))


if __name__ == "__main__":
    main()
