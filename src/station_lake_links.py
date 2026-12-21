"""Which lakes lie upstream of each BAFU station? Geometric test on catchments: a lake is upstream of a station if its total catchment lies
(>= 90 % of its area) inside the station catchment. Only the outermost lakes are kept (a lake nested in another lake's catchment is dropped),
so that the water leaving the station has passed through them last.
Output: data/Level1/station_lakes.csv (station, lakes, lake_basin_share = area of those lake catchments / station catchment area)
Run from the project root: python src/station_lake_links.py"""
from pathlib import Path

import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ez = gpd.read_file(ROOT / "data/Level1/catchments/ezg_all.gpkg").set_index("EZGNR")
lc = pd.read_csv(ROOT / "data/Level1/catchments/lake_catchments.csv")
sc = gpd.read_file(ROOT / "data/Level1/catchments/station_catchments.gpkg")
lg = {r.lake: ez.geometry.loc[r.EZGNR].buffer(0) for r in lc.itertuples() if r.EZGNR in ez.index}
# Lake Constance: its catchment is mostly outside Switzerland, so it is absent from lake_catchments.csv. The lake polygon is used for the
# containment test and the total catchment area (11 487 km2, Obersee plus Untersee, IGKB) as the weight. The Untersee is the outermost lake.
EXTRA_BASIN_KM2 = {"Bodensee Untersee": 11487.0}
lkp = gpd.read_file(ROOT / "data/Level1/catchments/lakes.gpkg")
for k in EXTRA_BASIN_KM2:
    lg[k] = lkp[lkp.Gewaessername == k].geometry.union_all().buffer(0)
AREA = {k: p.area for k, p in lg.items()}; AREA.update({k: v * 1e6 for k, v in EXTRA_BASIN_KM2.items()})
inside = lambda a, b: a.intersection(b).area / a.area >= 0.9
rows = []
for r in sc.itertuples():
    g = r.geometry.buffer(0)
    ups = [k for k, p in lg.items() if AREA[k] < g.area and inside(p, g)]
    keep = [k for k in ups if not any(j != k and AREA[j] > AREA[k] and inside(lg[k], lg[j]) for j in ups)]
    rows.append(dict(station=str(r.station), label=r.label, lakes=";".join(keep), lake_basin_share=min(1.0, sum(AREA[k] for k in keep) / g.area)))
out = pd.DataFrame(rows); out.to_csv(ROOT / "data/Level1/station_lakes.csv", index=False, float_format="%.3f")
print(out[out.lakes != ""].to_string(index=False))
print(len(out[out.lakes != ""]), "of", len(out), "stations have an upstream lake")
