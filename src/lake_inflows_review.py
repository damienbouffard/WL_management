"""Systematic review of the lake inflows larger than 30 km2 (data/Level2/lake_inflows/lake_inflows_<date>.csv, from src/lake_inflows.py).

For each inflow: (a) BAFU stations whose river name equals the inflow name (normalized) and whose catchment overlaps the inflow catchment, even when the
station was not matched by the 50 % area rule; (b) all stations nested in the catchment and the share of the area they cover; (c) modeled runoff in mm/yr
(plausible range 150-3500); (d) the lakes lying inside the catchment (why `contains_lake`); (e) other lakes within 60 m of the outlet; (f) lake name check.
Output: data/Level2/lake_inflows/lake_inflows_review_<date>.csv.  Maps: src/lake_inflows_maps.py.  Usage: python src/lake_inflows_review.py [min_km2]
"""
import os, sys, datetime, unicodedata, re
import geopandas as gpd, pandas as pd, numpy as np
from shapely.strtree import STRtree
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATE = datetime.date.today().isoformat()
D = os.path.join(ROOT, "data/Level2/lake_inflows")

# Lake type, assigned by hand from the lake names (not from a data table): reservoirs of hydropower or river dams, and the two polygons without a usable BAFU name
RESERVOIR = {"Lago di Vogorno", "Wohlensee", "Klingnauer Stausee", "Schiffenensee", "Grimselsee", "Lac de Gruyère", "Sihlsee", "Klöntaler See", "Lai da Marmorera", "Dranse de Bagnes", "-", "nan", ""}
NOTE = {161932: "unnamed in the BAFU table (river code CH0135660000, all reaches of that code unnamed; Limmat basin); outlet 66 m from the Linthkanal, Zürichsee upper end", 190316: "unnamed in the BAFU table (river code CH0110240000, all reaches unnamed; Ticino basin); 309 m from the Ticino mouth, Lago Maggiore",
        176546: "lake polygon named '-' in the BAFU table is the Alpnachersee (Vierwaldstättersee)", 173521: "lake polygon without a name: reservoir on the Rhône below Geneva and below the Arve (Verbois or Chèvres, not confirmed)"}

def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(la|le|les|l|der|die|das|il|the)\b", " ", s); s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s

def main(min_km2=30.0):
    R = pd.read_csv(os.path.join(D, f"lake_inflows_{DATE}.csv"), dtype={"q_station": str, "wt_station": str}).fillna({"q_station": "", "wt_station": "", "check": ""})
    R = R[R.distinct & (R.area_km2 >= min_km2)].copy()
    E = gpd.read_file(os.path.join(ROOT, "data/Level1/catchments/ezg_all.gpkg")).set_index("EZGNR")
    L = gpd.read_file(os.path.join(ROOT, "data/Level1/catchments/lakes.gpkg"))
    S = pd.read_csv(os.path.join(ROOT, "data/Level1/catchments/station_catchments.csv"), usecols=["station", "label", "river", "EZGNR", "area_km2"])
    Q = pd.read_csv(os.path.join(ROOT, "data/Level2/national/q_summary.csv")).set_index("EZGNR")
    geoms = E.geometry; sg = [geoms[e] for e in S.EZGNR]; stree = STRtree(sg)
    lakes_tree = STRtree(L.geometry.values)
    out = []
    for r in R.itertuples():
        g = geoms[r.EZGNR]; nm = norm(r.river)
        near = []; nested = []
        for k in stree.query(g, predicate="intersects"):
            s = S.iloc[k]; inter = g.intersection(sg[k]).area
            inside = inter / sg[k].area
            if inside >= 0.98 and s.EZGNR != r.EZGNR: nested.append((s.station, s.area_km2))
            elif s.EZGNR == r.EZGNR: nested.append((s.station, s.area_km2))
            if norm(s.river) == nm and nm != "unnamed":
                near.append(f"{s.station}:{s.label} ({s.area_km2:.0f} km2, {100*inside:.0f}% inside, {'matched' if str(s.station) in r.q_station.split(';') else 'NOT matched'})")
        from shapely.ops import unary_union
        ids = {str(a) for a, _ in nested}
        ug = unary_union([sg[k] for k in range(len(S)) if str(S.station.iloc[k]) in ids]) if ids else None
        cover = g.intersection(ug).area / g.area if ug is not None else 0.0     # share of the catchment area gauged (union: nested stations not counted twice)
        lk = [str(L.Gewaessername[i]) for i in lakes_tree.query(g, predicate="contains")]
        lk = sorted({x for x in lk if x != r.lake})
        pt = gpd.GeoSeries.from_xy([r.outlet_x], [r.outlet_y], crs=2056).iloc[0]
        other = sorted({str(L.Gewaessername[i]) for i in lakes_tree.query(pt.buffer(60), predicate="intersects")} - {r.lake})
        rq = Q.q_mean.get(r.EZGNR, np.nan); ro = rq * 3.15576e7 / (r.area_km2 * 1e6) * 1000 if rq == rq else np.nan
        flags = []
        if not r.q_measured and any(int(x.split("% inside")[0].split(", ")[-1]) >= 50 for x in near): flags.append("same-name station mostly inside, not matched")
        if ro == ro and not (150 <= ro <= 3500): flags.append("runoff outside 150-3500 mm/yr")
        if rq != rq: flags.append("no national model flow")
        if other: flags.append("outlet also at " + "/".join(other))
        if str(r.lake) in ("-", "nan") or r.river == "(unnamed)": flags.append("name to resolve")
        if r.q_measured and cover < 0.5: flags.append("station cover < 50 %")
        if not r.q_measured and 0.2 <= cover < 0.5: flags.append(f"partial discharge cover {100 * cover:.0f} %")
        out.append(dict(lake=r.lake, river=r.river, EZGNR=r.EZGNR, area_km2=r.area_km2, lon=r.lon, lat=r.lat, outlet_x=r.outlet_x, outlet_y=r.outlet_y, link=r.link, q_station=r.q_station, wt_station=r.wt_station,
                        stations_nested=";".join(str(s) for s, _ in nested), station_area_share=round(cover, 2), q_status=("measured" if r.q_measured else "partial" if cover >= 0.2 else "none"), same_name_stations=" | ".join(near),
                        model_q_mean_m3s=round(rq, 3) if rq == rq else np.nan, model_runoff_mm_yr=round(ro) if ro == ro else np.nan,
                        lakes_inside=";".join(lk), other_lakes_at_outlet=";".join(other), flags="; ".join(flags)))
    P = pd.DataFrame(out); P.insert(1, "lake_kind", np.where(P.lake.astype(str).isin(RESERVOIR), "reservoir", "natural")); P["note"] = P.EZGNR.map(NOTE).fillna(""); P.to_csv(os.path.join(D, f"lake_inflows_review_{DATE}.csv"), index=False)
    print(len(P), "inflows reviewed;", (P["flags"] != "").sum(), "with a flag")
    return P

if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 30.0)
