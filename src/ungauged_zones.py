"""Gauged and ungauged parts of the catchment of every lake of the water-balance table.

For each lake: total catchment at its outlet (BAFU 'Gesamteinzugsgebiet' of the lake polygon that has the largest catchment),
minus the lake surface, minus the union of the catchments of the BAFU gauging stations that lie inside it. Outlet stations (catchment
almost equal to the lake's) and stations with a doubtful station-catchment link are not counted as inflow gauges.

Usage: python src/ungauged_zones.py UNZIPPED_BAFU_CATCHMENT_DIR
Output: data/Level1/catchments/ungauged_zones.gpkg (layers: gauged, ungauged, lakes), data/Level2/ungauged_zones_by_lake.csv,
        figures/map_ungauged_zones.png
"""
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import shapely
from shapely.ops import unary_union

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
src = Path(sys.argv[1])
CAT = ROOT / "data/Level1/catchments"

NAMES = {"Lac Léman": ["Le Léman"], "Lac de Neuchâtel": ["Lac de Neuchâtel"], "Bielersee": ["Bielersee"], "Murtensee": ["Murtensee"],
         "Thunersee": ["Thunersee"], "Brienzersee": ["Brienzersee"], "Vierwaldstättersee": ["Vierwaldstättersee"], "Zugersee": ["Zugersee"],
         "Zürichsee": ["Zürichsee"], "Walensee": ["Walensee"], "Bodensee (Obersee)": ["Bodensee Obersee"], "Bodensee (Untersee)": ["Bodensee Untersee"],
         "Lago di Lugano": ["Lago di Lugano"], "Lago Maggiore": ["Lago Maggiore"], "Sempachersee": ["Sempacher See"], "Hallwilersee": ["Hallwilersee"],
         "Baldeggersee": ["Baldegger See"], "Ägerisee": ["Aegerisee"], "Sarnersee": ["Sarnersee"], "Lac de Joux": ["Lac de Joux"],
         "Silsersee": ["Silsersee"], "Silvaplanersee": ["Silvaplauna"], "St. Moritzersee": ["S. Murezzan"]}

lk = gpd.read_file(CAT / "lakes.gpkg")
lk["geometry"] = lk.geometry.map(shapely.force_2d)
nm = lk["Gewaessername"].fillna("")
country = gpd.read_file(CAT / "country.gpkg").geometry.iloc[0]
st = gpd.read_file(CAT / "station_catchments.gpkg")
st["geometry"] = st.geometry.map(shapely.force_2d).buffer(0)
meta = pd.read_csv(CAT / "station_catchments.csv", dtype={"station": str}).set_index("station")
st = st[st["station"].map(meta["link_quality"]) == "good"].copy()
st["area"] = st.geometry.area

# total catchment of each candidate lake polygon
ids = sorted(lk[nm.map(lambda n: any(k in n for v in NAMES.values() for k in v))]["EZGNR"].unique())
geb = gpd.read_file(src / "Gesamteinzugsgebiete.gpkg", layer="Gesamteinzugsgebiete", where="EZGNR IN (%s)" % ",".join(map(str, ids)))
geb = geb.drop_duplicates("EZGNR").set_index("EZGNR")
geb["geometry"] = geb.geometry.map(shapely.force_2d).simplify(100).buffer(0)

rows, g_geoms, u_geoms, l_geoms = [], [], [], []
for lake, keys in NAMES.items():
    polys = lk[nm.map(lambda n: any(k in n for k in keys))]
    polys = polys[polys.EZGNR.isin(geb.index)]
    if polys.empty:
        continue
    best = max(polys.EZGNR, key=lambda e: geb.loc[e].geometry.area)
    C = geb.loc[best].geometry
    L = unary_union(list(polys.geometry))
    land = C.difference(L.buffer(50))
    inside = st[(st.geometry.intersection(C).area / st["area"] > 0.98) & (st["area"] < 0.85 * C.area)]
    G = unary_union(list(inside.geometry)).intersection(land) if len(inside) else shapely.Polygon()
    U = land.difference(G)
    ch = shapely.intersection(U, country)
    rows.append(dict(lake=lake, catchment_km2=C.area / 1e6, lake_km2=L.area / 1e6, gauged_km2=G.area / 1e6, ungauged_km2=U.area / 1e6,
                     ungauged_pct=100 * U.area / land.area, ungauged_in_CH_km2=ch.area / 1e6, land_in_CH_km2=shapely.intersection(land, country).area / 1e6,
                     n_gauges=len(inside)))
    g_geoms.append((lake, G)); u_geoms.append((lake, U)); l_geoms.append((lake, L))
out = pd.DataFrame(rows)
out["ungauged_pct_CH"] = 100 * out["ungauged_in_CH_km2"] / out["land_in_CH_km2"]
out.round(1).to_csv(ROOT / "data/Level2/ungauged_zones_by_lake.csv", index=False)
print(out.round(1).sort_values("ungauged_km2", ascending=False).to_string(index=False))

for name, g in (("gauged", g_geoms), ("ungauged", u_geoms), ("lakes", l_geoms)):
    gpd.GeoDataFrame({"lake": [a for a, _ in g]}, geometry=[b.simplify(100) for _, b in g], crs=2056).to_file(CAT / "ungauged_zones.gpkg", layer=name, driver="GPKG")

# union over all lakes (nested catchments merge) for the national map
Gall = unary_union([g for _, g in g_geoms]); Uall = unary_union([u for _, u in u_geoms]).difference(Gall)
Lall = unary_union([l for _, l in l_geoms])
print(f"all lake catchments together: gauged {Gall.area/1e6:.0f} km2, ungauged {Uall.area/1e6:.0f} km2 ({100*Uall.area/(Gall.area+Uall.area):.0f} %); in Switzerland ungauged {shapely.intersection(Uall,country).area/1e6:.0f} km2")

fig = plt.figure(figsize=(15, 7.4))
ax = fig.add_axes([0.02, 0.04, 0.60, 0.92]); bx = fig.add_axes([0.70, 0.16, 0.28, 0.78])
gpd.GeoSeries([country], crs=2056).boundary.plot(ax=ax, color="k", lw=0.8)
gpd.GeoSeries([Gall], crs=2056).plot(ax=ax, color="#7fc97f", alpha=0.85)
gpd.GeoSeries([Uall], crs=2056).plot(ax=ax, color="#fdae61", alpha=0.95)
gpd.GeoSeries([Lall], crs=2056).plot(ax=ax, color="#08519c")
ptsx = [g.centroid.x for _, g in l_geoms]
sub = meta.loc[meta.index.isin(st["station"])]
ax.scatter(sub["x"], sub["y"], s=6, color="0.25", zorder=4)
for lake, L in l_geoms:
    if lake in ("Lac Léman", "Lago Maggiore", "Bodensee (Obersee)", "Lac de Neuchâtel", "Vierwaldstättersee", "Zürichsee", "Thunersee", "Lago di Lugano", "Walensee", "Lac de Joux", "Silsersee"):
        short = {"Lac Léman": "Léman", "Lac de Neuchâtel": "Neuchâtel", "Lac de Joux": "Joux", "Lago di Lugano": "Lugano", "Lago Maggiore": "Maggiore", "Bodensee (Obersee)": "Bodensee"}
        ax.annotate(short.get(lake, lake), (L.centroid.x, L.centroid.y), xytext=(5, 5), textcoords="offset points", fontsize=8, weight="bold", color="#08306b", bbox=dict(fc="w", ec="none", alpha=0.7, pad=0.5))
ax.set_xlim(2480000, 2850000); ax.set_ylim(1060000, 1300000); ax.set_aspect("equal"); ax.axis("off")
ax.legend(handles=[Patch(fc="#7fc97f", label="Catchment area upstream of a BAFU gauge (gauged)"), Patch(fc="#fdae61", label="Rest of the lake catchments (ungauged)"),
                   Patch(fc="#08519c", label="Lakes of the table"), Line2D([], [], marker="o", ls="", color="0.25", ms=3, label="Discharge stations used")],
          loc="upper left", fontsize=8, framealpha=0.95)
ax.set_title("Catchments of the 23 lakes: gauged and ungauged zones (foreign parts included)", fontsize=11)
o = out.sort_values("ungauged_pct_CH")
bx.barh(o["lake"], 100 - o["ungauged_pct_CH"], color="#7fc97f"); bx.barh(o["lake"], o["ungauged_pct_CH"], left=100 - o["ungauged_pct_CH"], color="#fdae61")
bx.set_xlim(0, 100); bx.set_xlabel("Share of the land catchment in Switzerland (%)"); bx.tick_params(axis="y", labelsize=8)
bx.set_title("Ungauged share by lake (orange)", fontsize=10)
fig.savefig(ROOT / "figures/map_ungauged_zones.png", dpi=150)
