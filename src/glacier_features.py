"""Glacier descriptors per catchment from the Swiss Glacier Inventory 2016 (GLAMOS, data/Level0/glamos/sgi2016).

For every catchment of data/Level1/catchments/ezg_all.gpkg (total upstream area): glacier area inside it (polygon intersection), glacier fraction,
area-weighted mean glacier elevation and lowest elevation of the glaciers touching it.
Output: data/Level1/catchments/glacier_features.csv (EZGNR, glac_area_km2, glac_frac, glac_z_mean, glac_z_min).
Run from the project root: python src/glacier_features.py
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if __name__ == "__main__":
    g = gpd.read_file(ROOT / "data/Level0/glamos/sgi2016/SGI_2016_glaciers.shp")[["masl_mean", "masl_min", "geometry"]]
    g["geometry"] = g.geometry.buffer(0)
    ez = gpd.read_file(ROOT / "data/Level1/catchments/ezg_all.gpkg")[["EZGNR", "area_km2", "geometry"]]
    ez["geometry"] = ez.geometry.buffer(0)
    j = gpd.sjoin(g.reset_index(names="gi"), ez, predicate="intersects")
    ia = []
    for r in j.itertuples():
        ia.append(r.geometry.intersection(ez.geometry.iloc[r.index_right]).area / 1e6)
    j["a"] = ia
    j = j[j.a > 0]
    agg = j.groupby("EZGNR").apply(lambda d: pd.Series(dict(glac_area_km2=d.a.sum(), glac_z_mean=np.average(d.masl_mean, weights=d.a), glac_z_min=d.masl_min.min())), include_groups=False)
    out = ez[["EZGNR", "area_km2"]].merge(agg, on="EZGNR", how="left")
    out["glac_area_km2"] = out.glac_area_km2.fillna(0.0); out["glac_frac"] = (out.glac_area_km2 / out.area_km2).clip(0, 1)
    out[["EZGNR", "glac_area_km2", "glac_frac", "glac_z_mean", "glac_z_min"]].to_csv(ROOT / "data/Level1/catchments/glacier_features.csv", index=False, float_format="%.4f")
    print(len(g), "glaciers", round(g.geometry.area.sum() / 1e6), "km2;", (out.glac_area_km2 > 0).sum(), "catchments with glaciers")
