"""Overview map of the data used: lakes, BAFU stations, Léman catchments and mean annual rain (RhiresD).

Usage: python src/map_overview.py UNZIPPED_SWISSBOUNDARIES_DIR   (only needed the first time, to extract the country outline)
Output: figures/map_data_overview.png
"""
import glob
import json
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib
import matplotlib.cm
import matplotlib.colors
import numpy as np
import pandas as pd
import xarray as xr

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
CAT = ROOT / "data/Level1/catchments"

# country outline (kept in Level1 so the map can be rebuilt without the 2 GB catchment archive)
cfile = CAT / "country.gpkg"
if not cfile.exists():
    sb = glob.glob(str(Path(sys.argv[1]) / "*.gpkg"))[0]
    land = gpd.read_file(sb, layer="tlm_landesgebiet")
    land = land[land["objektart"] == "Land"]
    gpd.GeoDataFrame(geometry=[land.geometry.union_all().simplify(150)], crs=2056).to_file(cfile, driver="GPKG")
country = gpd.read_file(cfile)

# mean annual rain 2014-2025 (cached)
rfile = ROOT / "data/Level2/rhiresd_annual_mean_2014_2025.nc"
if not rfile.exists():
    fs = sorted(glob.glob(str(ROOT / "data/Level0/meteoswiss_rhiresd/*.nc")))
    m = sum(xr.open_dataset(f)["RhiresD"].mean("time").values for f in fs) / len(fs) * 365.25
    g0 = xr.open_dataset(fs[0])
    xr.DataArray(m, coords={"N": g0["N"], "E": g0["E"]}, dims=("N", "E"), name="rain_mm_per_year").to_netcdf(rfile)
rain = xr.open_dataarray(rfile)

lakes = gpd.read_file(CAT / "lakes.gpkg")
catch = gpd.read_file(CAT / "station_catchments.gpkg")
table = pd.read_csv(ROOT / "data/Level1/lakes_bafu_stations.csv", dtype=str)
feats = json.load(open(ROOT / "data/Level0/bafu/hydro_sensor_pq.geojson"))["features"]
pt = {f["properties"]["key"]: (f["geometry"]["coordinates"], f["properties"]["metric"]) for f in feats}

lvl = {s for v in table["level_station_ids"] for s in v.split(";")}
out = set(table["outflow_candidate_id"].dropna()) - {""}
tribs = {"2486": "Veveyse", "2203": "Grande Eau", "2432": "Venoge", "2433": "Aubonne", "2493": "Promenthouse"}
rhone_in, rhone_out = "2009", "2606"

# highlight the lakes of the table (by BAFU lake name; basins of the same lake share the name)
LAKE_NAMES = ["Le Léman", "Bodensee", "Lago Maggiore", "Lac de Neuchâtel", "Zürichsee", "Vierwaldstättersee", "Thunersee", "Bielersee",
              "Zugersee", "Brienzersee", "Lago di Lugano", "Walensee", "Murtensee", "Sempacher See", "Hallwilersee", "Lac de Joux",
              "Sarnersee", "Aegerisee", "Baldegger See", "Silsersee", "Lej da Silvaplauna", "San Murezzan"]
from shapely.geometry import Point
nm = lakes["Gewaessername"].fillna("")
lk_hl = lakes[nm.map(lambda n: any(k in n for k in LAKE_NAMES))]

OFF = {"2486": (8, 8), "2203": (8, -12), "2432": (8, 6), "2433": (-30, 12), "2493": (-8, -16)}
cols = {"2009": "#d95f02", "2486": "#1b9e77", "2203": "#7570b3", "2432": "#e7298a", "2433": "#66a61e", "2493": "#e6ab02"}
fig = plt.figure(figsize=(16, 8.2))
axs = [fig.add_axes([0.03, 0.06, 0.60, 0.88]), fig.add_axes([0.66, 0.50, 0.32, 0.44]), fig.add_axes([0.66, 0.17, 0.32, 0.30])]
ax, az, al = axs


def base(a, ext):
    a.imshow(rain.values, origin="lower", extent=[rain.E.min() - 500, rain.E.max() + 500, rain.N.min() - 500, rain.N.max() + 500],
             cmap="Greys", vmin=600, vmax=3000, alpha=0.35, zorder=0)
    country.boundary.plot(ax=a, color="k", lw=0.8, zorder=2)
    lakes.plot(ax=a, color="#cfe3f3", zorder=2)
    a.set_xlim(ext[0], ext[1]); a.set_ylim(ext[2], ext[3]); a.set_aspect("equal")
    a.set_xticks([]); a.set_yticks([]); a.set_xlabel(""); a.set_ylabel("")


# --- overview ---
base(ax, (2480000, 2840000, 1070000, 1300000))
lk_hl.plot(ax=ax, color="#08519c", zorder=3)
for n, (xy, met) in pt.items():
    if met.startswith("discharge") and n not in lvl:
        ax.plot(*xy, "o", color="0.45", ms=2.5, zorder=3)
catch[catch["station"].isin(cols)].plot(ax=ax, color=[cols[s] for s in catch[catch["station"].isin(cols)]["station"]], alpha=0.0, zorder=3)
big_c = catch[catch["station"] == rhone_out]
big_c.boundary.plot(ax=ax, color="#d95f02", lw=1.2, zorder=3)
for s in lvl: ax.plot(*pt[s][0], "^", color="#08519c", mec="w", mew=0.6, ms=7, zorder=5)
for s in out:
    if s in pt: ax.plot(*pt[s][0], "s", color="#cb181d", mec="w", mew=0.6, ms=6, zorder=5)
for s in tribs: ax.plot(*pt[s][0], "o", color="#1b9e77", mec="k", mew=0.6, ms=6, zorder=5)
ax.plot(*pt[rhone_in][0], "o", color="#d95f02", mec="k", mew=0.6, ms=7, zorder=5)
# labels of the lakes in the table
names = {"2209": "Zürichsee", "2207": "Vierwaldstättersee", "2032": "Bodensee", "2022": "Lago Maggiore", "2021": "Lago di Lugano", "2642": "Neuchâtel",
         "2208": "Biel", "2093": "Thun", "2023": "Brienz", "2028": "Léman", "2017": "Zug", "2118": "Walen", "2004": "Murten"}
for s, nm in names.items():
    x, y = pt[s][0]; ax.annotate(nm, (x, y), xytext=(7, 7), textcoords="offset points", fontsize=8, weight="bold", bbox=dict(fc="w", ec="none", alpha=0.6, pad=0.5), color="#08306b", zorder=6)
ax.set_title("Data used in WL_management: lakes, BAFU stations, catchments and mean annual rain (RhiresD 2014-2025)", fontsize=11)
# zoom box
zx0, zx1, zy0, zy1 = 2490000, 2600000, 1100000, 1180000
ax.plot([zx0, zx1, zx1, zx0, zx0], [zy0, zy0, zy1, zy1, zy0], "k-", lw=1, zorder=6)
ax.text(zx0, zy1 + 3000, "zoom", fontsize=8)
# scale bar and north arrow
ax.plot([2490000, 2540000], [1078000, 1078000], "k-", lw=3); ax.text(2515000, 1081000, "50 km", ha="center", fontsize=8)
ax.annotate("N", xy=(2825000, 1290000), xytext=(2825000, 1268000), ha="center", arrowprops=dict(arrowstyle="-|>", color="k"), fontsize=10)
leg = [Line2D([], [], marker="^", ls="", color="#08519c", mec="w", label="Lake level station (23 lakes)"),
       Line2D([], [], marker="s", ls="", color="#cb181d", mec="w", label="Outflow station candidate (to verify)"),
       Line2D([], [], marker="o", ls="", color="#1b9e77", mec="k", label="Gauged Léman tributary (5)"),
       Line2D([], [], marker="o", ls="", color="#d95f02", mec="k", label="Rhône, Porte du Scex (inflow)"),
       Line2D([], [], marker="o", ls="", color="0.45", ms=4, label="Other discharge stations (rain-runoff training)"),
       Patch(fc="#08519c", label="Lakes of the water-balance table"), Patch(fc="#cfe3f3", label="Other lakes"),
       Line2D([], [], color="#d95f02", lw=1.2, label="Rhône catchment at Geneva (8 000 km²)"),
       Patch(fc="0.6", alpha=0.5, label="Grey shading: mean annual rain 600-3000 mm")]


# --- Léman zoom ---
base(az, (zx0, zx1, zy0, zy1))
lm = lk_hl[lk_hl.geometry.distance(Point(pt["2028"][0])) < 3000]
lm.plot(ax=az, color="#08519c", zorder=3)
rh = catch[catch["station"] == rhone_in]
rh.plot(ax=az, color=cols["2009"], alpha=0.25, zorder=1); rh.boundary.plot(ax=az, color=cols["2009"], lw=1.2, zorder=3)
for s in tribs:
    c = catch[catch["station"] == s]
    c.plot(ax=az, color=cols[s], alpha=0.45, zorder=2); c.boundary.plot(ax=az, color=cols[s], lw=1.0, zorder=3)
    x, y = pt[s][0]; az.plot(x, y, "o", color=cols[s], mec="k", ms=6, zorder=5)
    az.annotate(f"{tribs[s]} ({c.area_km2.iloc[0]:.0f} km²)", (x, y), xytext=OFF[s], textcoords="offset points", fontsize=7, zorder=6)
az.plot(*pt[rhone_in][0], "o", color=cols["2009"], mec="k", ms=7, zorder=5)
az.annotate(f"Rhône Porte du Scex ({rh.area_km2.iloc[0]:.0f} km²)", pt[rhone_in][0], xytext=(-10, -14), textcoords="offset points", fontsize=7, ha="right", zorder=6)
for s in ("2026", "2027", "2028"):
    az.plot(*pt[s][0], "^", color="#08519c", mec="w", ms=8, zorder=5)
    az.annotate({"2026": "Chillon", "2027": "St-Prex", "2028": "Genève"}[s], pt[s][0], xytext=(5, -9), textcoords="offset points", fontsize=7, zorder=6)
az.plot(*pt[rhone_out][0], "s", color="#cb181d", mec="w", ms=7, zorder=5)
az.annotate("Outflow Rhône Genève", pt[rhone_out][0], xytext=(6, -12), textcoords="offset points", fontsize=7, zorder=6)
az.set_xlim(zx0, zx1); az.set_ylim(zy0, zy1)
az.set_title("Lac Léman: water-balance inputs (catchments of the gauged inflows)", fontsize=9)

# --- legend, rain colour bar, sources ---
al.axis("off")
al.legend(handles=leg, loc="upper left", fontsize=7.5, framealpha=0.95)
im = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(600, 3000), cmap="Greys")
cax = fig.add_axes([0.67, 0.115, 0.30, 0.015])
cb = fig.colorbar(im, cax=cax, orientation="horizontal", alpha=0.35)
cb.set_label("Mean annual precipitation 2014-2025 (mm/yr)", fontsize=8); cb.ax.tick_params(labelsize=8)
fig.text(0.67, 0.065, "Sources: BAFU hydrodaten (stations, API); BAFU topographic catchments; MeteoSwiss RhiresD 1 km grid;\n"
         "swisstopo swissBOUNDARIES3D; lake areas from Datalakes morphology (not drawn). Coordinates: LV95.", fontsize=6.5, va="top")
for a_ in (ax, az):
    a_.set_xlabel(""); a_.set_ylabel("")
fig.savefig(ROOT / "figures/map_data_overview.png", dpi=150)
print("saved")
