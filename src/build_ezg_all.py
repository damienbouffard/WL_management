"""All BAFU total catchments (Gesamteinzugsgebiete, one per outlet) with their physiographic and land-cover tables.

Usage: python src/build_ezg_all.py UNZIPPED_BAFU_CATCHMENT_DIR
Output: data/Level1/catchments/ezg_all.gpkg  (polygon simplified to 200 m, EPSG:2056, area_km2)
        data/Level1/catchments/ezg_all_static.csv (EZGNR, area, hypsometric bands, mean altitude and slope, land cover, centroid)
"""
import sqlite3
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import pandas as pd
import shapely

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
src = Path(sys.argv[1]) / "Gesamteinzugsgebiete.gpkg"
g = gpd.read_file(src, layer="Gesamteinzugsgebiete")
print(len(g), "polygons;", g.columns.tolist())
g = g.drop_duplicates("EZGNR")
g["geometry"] = g.geometry.map(shapely.force_2d)
g["area_km2"] = g.geometry.area / 1e6
c = sqlite3.connect(src)
phys = pd.read_sql("select * from physiogeographie", c).drop_duplicates("EZGNR").drop(columns=["OBJECTID", "RELEASE_"])
land = pd.read_sql("select * from bodenbedeckung", c).drop_duplicates("EZGNR").drop(columns=["OBJECTID", "RELEASE_", "Gesamtflaeche", "CH_Teilflaeche", "Anteil_CH"])
t = g.drop(columns="geometry").merge(phys, on="EZGNR", how="left", suffixes=("", "_phys")).merge(land, on="EZGNR", how="left")
cen = g.geometry.centroid
t["x"], t["y"] = cen.x.values, cen.y.values
t.to_csv(ROOT / "data/Level1/catchments/ezg_all_static.csv", index=False, float_format="%.3f")
g[["EZGNR", "area_km2", "geometry"]].assign(geometry=g.geometry.simplify(200).buffer(0)).to_file(ROOT / "data/Level1/catchments/ezg_all.gpkg", driver="GPKG")
print(t.area_km2.describe().round(2).to_string()); print((t.area_km2 >= 10).sum(), "catchments >= 10 km2;", (t.area_km2 >= 1).sum(), ">= 1 km2")
