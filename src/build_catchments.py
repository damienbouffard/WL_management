"""Link BAFU discharge stations to BAFU topographic catchments and extract lake polygons.

Input : the unzipped BAFU 'wasser-einzugsgebietsgliederung' geopackages (EZG_Gewaesser.gpkg, Gesamteinzugsgebiete.gpkg),
        from data/Level0/bafu_catchments/wasser-einzugsgebietsgliederung_2056.gpkg.zip.
Output: data/Level1/catchments/
        station_catchments.gpkg         total upstream catchment of every station (simplified, EPSG:2056)
        lakes.gpkg                      standing-water polygons (202 lakes)
        station_catchments.csv          station, matched outlet, distance, area and catchment descriptors
Matching: nearest catchment outlet point (Gebietsauslass) of the same river within MAX_DIST; the 'Gesamteinzugsgebiet'
of that outlet is the total area upstream of it. A gauge a few hundred metres from the outlet gives an area error << 1 %,
the distance is reported so that doubtful links can be inspected.

Usage: python src/build_catchments.py UNZIPPED_DIR
"""
import json
import re
import sqlite3
import sys
import unicodedata
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
MAX_DIST = 1500.0  # m


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(la|le|les|l|der|die|das|il|the)\b", " ", s)
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def main(src):
    src = Path(src)
    out = ROOT / "data/Level1/catchments"
    out.mkdir(parents=True, exist_ok=True)

    # stations (discharge) with LV95 coordinates
    feats = json.load(open(ROOT / "data/Level0/bafu/hydro_sensor_pq.geojson"))["features"]
    rows = [{"station": f["properties"]["key"], "label": f["properties"]["label"],
             "river": f["properties"]["hydro_body_name"], "x": f["geometry"]["coordinates"][0],
             "y": f["geometry"]["coordinates"][1]}
            for f in feats if f["properties"]["metric"].startswith("discharge")]
    st = gpd.GeoDataFrame(rows, geometry=gpd.points_from_xy([r["x"] for r in rows], [r["y"] for r in rows]), crs=2056)

    aus = gpd.read_file(src / "EZG_Gewaesser.gpkg", layer="Gebietsauslass")
    aus["rn"] = aus["Gewaessername"].map(norm)
    # for each station: candidate outlets within MAX_DIST, same river name preferred
    res = []
    tree = aus.sindex
    for _, s in st.iterrows():
        cand = aus.iloc[tree.query(s.geometry.buffer(MAX_DIST))].copy()
        if cand.empty:
            res.append((np.nan, np.nan, np.nan, False)); continue
        cand["d"] = cand.geometry.distance(s.geometry)
        rn = norm(s["river"])
        same = cand[cand["rn"].map(lambda n: bool(n) and (rn in n or n in rn))]
        pick, ok = (same, True) if not same.empty else (cand, False)
        b = pick.sort_values("d").iloc[0]
        res.append((b["EZGNR"], b["Gewaessername"], b["d"], ok))
    st[["EZGNR", "outlet_river", "dist_m", "name_match"]] = pd.DataFrame(res, index=st.index)
    st = st.dropna(subset=["EZGNR"]).copy()
    st["EZGNR"] = st["EZGNR"].astype(int)
    print(len(st), "stations linked;", int((~st["name_match"]).sum()), "without river-name match")

    ids = sorted(st["EZGNR"].unique())
    where = "EZGNR IN (%s)" % ",".join(map(str, ids))
    geb = gpd.read_file(src / "Gesamteinzugsgebiete.gpkg", layer="Gesamteinzugsgebiete", where=where)
    geb = geb.drop_duplicates("EZGNR")  # a few EZGNR occur twice in the BAFU layer
    geb["area_km2"] = geb.geometry.area / 1e6
    con = sqlite3.connect(src / "Gesamteinzugsgebiete.gpkg")  # attribute tables are plain SQLite tables
    phys = pd.read_sql(f"SELECT * FROM physiogeographie WHERE {where}", con)
    land = pd.read_sql(f"SELECT * FROM bodenbedeckung WHERE {where}", con)
    con.close()
    phys = phys.drop_duplicates("EZGNR")
    land = land.drop_duplicates("EZGNR")
    keep_p = ["EZGNR", "ch_mean_z", "ch_mean_s", "min_z", "max_z", "mean_z", "mean_s", "Anteil_CH"]
    keep_l = ["EZGNR", "AS_Siedlungsflaechen", "AS_Landwirtschaftsflaechen", "AS_bestockteFlaechen", "AS_unproduktiveFlaechen"]
    desc = geb[["EZGNR", "area_km2"]].merge(phys[keep_p], on="EZGNR").merge(land[keep_l], on="EZGNR")
    tab = st.drop(columns="geometry").merge(desc, on="EZGNR", how="left")
    # 'good': same river name and outlet within 500 m; everything else needs a visual check before use in ML
    tab["link_quality"] = np.where(tab["name_match"] & (tab["dist_m"] < 500), "good", "check")
    tab.to_csv(out / "station_catchments.csv", index=False, float_format="%.3f")

    g = geb.copy()
    g["geometry"] = g.geometry.simplify(100)
    g = g.merge(st[["station", "label", "EZGNR"]], on="EZGNR")
    g.to_file(out / "station_catchments.gpkg", driver="GPKG")

    lakes = gpd.read_file(src / "EZG_Gewaesser.gpkg", layer="Teileinzugsgebiet", where="SEE = 'See_stehendesGW'")
    lakes["area_km2"] = lakes.geometry.area / 1e6
    lakes["geometry"] = lakes.geometry.simplify(20)
    lakes[["EZGNR", "Gewaessername", "area_km2", "geometry"]].to_file(out / "lakes.gpkg", driver="GPKG")
    print("lakes:", len(lakes))
    print(tab[tab["station"].isin(["2486", "2203", "2432", "2433", "2493", "2009", "2606"])][
        ["station", "label", "outlet_river", "dist_m", "name_match", "area_km2", "mean_z"]].to_string())


if __name__ == "__main__":
    main(sys.argv[1])
