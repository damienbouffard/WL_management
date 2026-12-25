"""Coordinates of the place where the national models predict discharge and temperature: the outlet of each BAFU catchment.
Output: data/Level2/national/catchment_outlets_2026-12-25.csv (EZGNR, name, area, outlet in CH1903+/LV95 and WGS84). Usage: python src/catchment_outlets.py"""
import os, subprocess, tempfile
import geopandas as gpd, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tmp = tempfile.mkdtemp()
subprocess.run(["unzip", "-o", "-q", os.path.join(ROOT, "data/Level0/bafu_catchments/wasser-einzugsgebietsgliederung_2056.gpkg.zip"), "EZG_Gewaesser.gpkg", "-d", tmp], check=True)
A = gpd.read_file(os.path.join(tmp, "EZG_Gewaesser.gpkg"), layer="Gebietsauslass")
ids = pd.read_csv(os.path.join(ROOT, "data/Level2/national/ids.csv"))
A = A.sort_values(["EZGNR", "Nebenarm"]).drop_duplicates("EZGNR")          # main arm first
A["outlet_x"] = A.geometry.x.round(1); A["outlet_y"] = A.geometry.y.round(1)
w = A.geometry.to_crs(4326); A["lon"] = w.x.round(5); A["lat"] = w.y.round(5)
A["river"] = A.Gewaessername.fillna("").str.split("|").str[0].str.strip()
o = ids[["EZGNR", "area_km2"]].merge(A[["EZGNR", "river", "outlet_x", "outlet_y", "lon", "lat"]], on="EZGNR", how="left")
o.to_csv(os.path.join(ROOT, "data/Level2/national/catchment_outlets_2026-12-25.csv"), index=False)
print(len(o), "catchments;", o.lon.isna().sum(), "without outlet point")
