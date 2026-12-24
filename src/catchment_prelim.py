"""Preliminary daily MeteoSwiss grids for the days after the last monthly RhiresD/TabsD file, reduced to station catchments.

The monthly final grids (RhiresD, TabsD) are published about a month late. The collection ch.meteoschweiz.ogd-surface-derived-grid also
holds one item per day (YYYYMMDD-ch) with the preliminary precipitation (RprelimD) and the temperature (TabsD) of the day before.
This script downloads those daily files and writes the catchment means in the same layout as the main tables:
  data/Level0/meteoswiss_prelim/*.nc                       (new files only)
  data/Level2/catchment_rain_prelim_daily.csv              (date x station, mm/d)
  data/Level2/catchment_tabs_prelim_daily.csv              (date x station, deg C)
The main tables are not changed; code that needs the latest days concatenates them (see prelim_tables()).
Days that also exist in the final grids are used to measure the difference between preliminary and final precipitation.

Run from the project root: python src/catchment_prelim.py [FIRST_DAY]      (default 2026-12-01)
"""
import json
import sys
import urllib.request
import warnings
from datetime import date, timedelta
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import xarray as xr

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
STAC = "https://data.geo.admin.ch/api/stac/v1/collections/ch.meteoschweiz.ogd-surface-derived-grid/items/"
DEST = ROOT / "data/Level0/meteoswiss_prelim"


def download(first):
    DEST.mkdir(exist_ok=True)
    d = first
    while d < date.today():
        try:
            item = json.load(urllib.request.urlopen(f"{STAC}{d:%Y%m%d}-ch", timeout=60))
        except Exception as e:   # noqa: BLE001
            print(d, "no item", e); d += timedelta(days=1); continue
        for name, a in item["assets"].items():
            if name.split(".")[1].split("_")[0] not in ("rprelimd", "tabsd") or (DEST / name).exists():
                continue
            with urllib.request.urlopen(a["href"], timeout=300) as r:
                (DEST / name).write_bytes(r.read())
            print("ok", name)
        d += timedelta(days=1)


def masks_for(sample):
    cat = gpd.read_file(ROOT / "data/Level1/catchments/station_catchments.gpkg")
    g = xr.open_dataset(sample); xx, yy = np.meshgrid(g["E"].values, g["N"].values); out = {}
    for _, r in cat.iterrows():
        geom = shapely.force_2d(r.geometry); x0, y0, x1, y1 = geom.bounds
        sel = (xx >= x0 - 1000) & (xx <= x1 + 1000) & (yy >= y0 - 1000) & (yy <= y1 + 1000)
        m = np.zeros(xx.shape, bool); m[sel] = shapely.contains_xy(geom, xx[sel], yy[sel]); out[r["station"]] = m
    return out


def means(files, var):
    masks = masks_for(files[0]); rows = {}
    for f in files:
        ds = xr.open_dataset(f); v = ds[var].values
        t = pd.DatetimeIndex(ds["time"].values)
        for i, day in enumerate(t):
            rows[day.normalize()] = {k: (float(np.nanmean(v[i][m])) if m.sum() else np.nan) for k, m in masks.items()}
    return pd.DataFrame(rows).T.sort_index().rename_axis("date")


def prelim_tables():
    """(rain, temperature) of the preliminary days, as written by this script."""
    return (pd.read_csv(ROOT / "data/Level2/catchment_rain_prelim_daily.csv", index_col=0, parse_dates=True),
            pd.read_csv(ROOT / "data/Level2/catchment_tabs_prelim_daily.csv", index_col=0, parse_dates=True))


if __name__ == "__main__":
    first = date.fromisoformat(sys.argv[1]) if len(sys.argv) > 1 else date(2026, 12, 1)
    download(first)
    rf = sorted(DEST.glob("*rprelimd*.nc")); tf = sorted(DEST.glob("*tabsd*.nc"))
    var_r = next(k for k in xr.open_dataset(rf[0]).data_vars if k.lower().startswith("rprelim")); var_t = next(k for k in xr.open_dataset(tf[0]).data_vars if k.lower().startswith("tabs"))
    R = means(rf, var_r); T = means(tf, var_t)
    R.to_csv(ROOT / "data/Level2/catchment_rain_prelim_daily.csv", float_format="%.2f"); T.to_csv(ROOT / "data/Level2/catchment_tabs_prelim_daily.csv", float_format="%.2f")
    print(R.index.min().date(), "to", R.index.max().date(), len(R), "days;", R.shape[1], "catchments; mean rain %.2f mm/d, mean T %.1f degC" % (np.nanmean(R.values), np.nanmean(T.values)))
    final = pd.read_csv(ROOT / "data/Level2/catchment_rain_daily.csv", index_col=0, parse_dates=True)
    both = R.index.intersection(final.index)
    if len(both):
        a, b = R.loc[both].stack(), final.loc[both].stack(); j = pd.concat([a, b], axis=1).dropna()
        print("overlap with final RhiresD:", len(both), "days; ratio of totals %.3f, correlation %.3f" % (j.iloc[:, 0].sum() / j.iloc[:, 1].sum(), j.corr().iloc[0, 1]))
