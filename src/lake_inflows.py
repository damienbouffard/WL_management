"""Direct inflows of every lake (>= 1 km2) with river names, measurement coverage and duplicate checks.

An inflow = a BAFU catchment outlet point (layer Gebietsauslass of EZG_Gewaesser.gpkg, data/Level0/bafu_catchments) within 60 m of a lake polygon, or 60 m to 1 km when the catchment (>= 5 km2) does not contain the lake (column link),
excluding the lake's own outlet catchment. Names come from Gebietsauslass, then from the receiving river reach (VorfluterAbschnitt).
Measured information: a BAFU station on the same catchment, or on a nested catchment covering >= 50 % of its area (discharge), and the same with
daily water temperature (data/Level0/bafu/daily_wt, non-empty files). Model information: the catchment is in the national run (data/Level2/national).
Checks (column `check`): side_arm (Nebenarm = 1), nested_in_other_inflow (catchment contained in another inflow of the same lake), same_area_as_other
(area within 0.5 % of another inflow of the same lake), same_name_twice, contains_lake (information only: the catchment contains another lake, e.g. the outflow of an upstream lake), close_outlet (outlet within 150 m of another inflow of the same lake with the same river name: possible split of one river mouth).
Outputs: data/Level2/lake_inflows/lake_inflows_<date>.csv and lake_inflows_summary_<date>.csv.  Usage: python src/lake_inflows.py
"""
import os, tempfile, subprocess, datetime
import geopandas as gpd, pandas as pd, numpy as np
from shapely.strtree import STRtree
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATE = datetime.date.today().isoformat()
OUT = os.path.join(ROOT, "data/Level2/lake_inflows")

def main(min_lake_km2=1.0):
    tmp = tempfile.mkdtemp()
    # the archive uses a compression method python's zipfile cannot read: use the unzip command
    subprocess.run(["unzip", "-o", "-q", os.path.join(ROOT, "data/Level0/bafu_catchments/wasser-einzugsgebietsgliederung_2056.gpkg.zip"), "EZG_Gewaesser.gpkg", "-d", tmp], check=True)
    W = os.path.join(tmp, "EZG_Gewaesser.gpkg")
    A = gpd.read_file(W, layer="Gebietsauslass"); V = gpd.read_file(W, layer="VorfluterAbschnitt", ignore_geometry=True)
    E = gpd.read_file(os.path.join(ROOT, "data/Level1/catchments/ezg_all.gpkg")).set_index("EZGNR")
    L = gpd.read_file(os.path.join(ROOT, "data/Level1/catchments/lakes.gpkg")); L = L[L.area_km2 >= min_lake_km2]
    S = pd.read_csv(os.path.join(ROOT, "data/Level1/catchments/station_catchments.csv"), usecols=["station", "EZGNR", "label"])
    d = os.path.join(ROOT, "data/Level0/bafu/daily_wt/")
    wt = {f.split("_")[0] for f in os.listdir(d) if os.path.getsize(d + f) > 200}
    S["wt"] = S.station.astype(str).isin(wt)
    ids = set(pd.read_csv(os.path.join(ROOT, "data/Level2/national/ids.csv")).EZGNR)
    Q = pd.read_csv(os.path.join(ROOT, "data/Level2/national/q_summary.csv")).set_index("EZGNR")
    # lake name of the largest-basin polygon: sub-lakes of the same name are one lake
    lake_ezgs = set(L.EZGNR)
    j = gpd.sjoin_nearest(A, L[["EZGNR", "Gewaessername", "area_km2", "geometry"]].rename(columns={"EZGNR": "lake_ezg", "Gewaessername": "lake", "area_km2": "lake_km2"}),
                          how="inner", distance_col="dist_m", max_distance=1000)
    j = j[~j.EZGNR.isin(lake_ezgs)].copy()      # inflows of lake A that are themselves the outlet of another listed lake are kept below as lake_outflow
    j = j[j.EZGNR != j.lake_ezg]
    # outlets 60 m to 1 km from the lake: the BAFU reach network stops before the lake for some rivers that cross a town (e.g. La Morges, 593 m).
    # They count as inflows when the catchment does not contain the lake (otherwise it is downstream of it) and covers at least 5 km2.
    Ea = gpd.read_file(os.path.join(ROOT, "data/Level1/catchments/ezg_all.gpkg")).set_index("EZGNR")
    Lg = L.set_index("EZGNR").geometry
    def keep(r):
        if r.dist_m <= 60: return True
        if Ea.area_km2.get(r.EZGNR, 0) < 5: return False
        gl = Lg.get(r.lake_ezg); g = Ea.geometry.get(r.EZGNR)
        if gl is None or g is None or isinstance(gl, gpd.GeoSeries): return False
        return g.intersection(gl).area < 0.5 * gl.area and g.distance(gl) < 1000
    j = j[j.apply(keep, axis=1)].copy()
    vname = V.dropna(subset=["Gewaessername"]).drop_duplicates("EZGNR").set_index("EZGNR").Gewaessername
    j["name"] = j.Gewaessername.fillna(j.EZGNR.map(vname)).fillna("(unnamed)")
    j["name"] = j.name.str.split("|").str[0].str.strip()
    j["area_km2"] = j.EZGNR.map(E.area_km2)
    geoms = E.geometry.values; idx = E.index.values; pos = {e: i for i, e in enumerate(idx)}
    tree = STRtree(geoms)
    stat_ezg = set(S.EZGNR)
    rows = []
    for lake, g in j.groupby("lake"):
        g = g.drop_duplicates("EZGNR")
        gp = g.set_index("EZGNR").geometry; gn = g.set_index("EZGNR")["name"]
        gl = {r.EZGNR: geoms[pos[r.EZGNR]] for r in g.itertuples() if r.EZGNR in pos}
        for r in g.itertuples():
            e = r.EZGNR
            if e not in pos: continue
            ge = gl[e]; ae = ge.area; chk = []
            if r.Nebenarm == 1: chk.append("side_arm")
            for e2, g2 in gl.items():
                if e2 == e: continue
                inter = ge.intersection(g2).area
                if r.geometry.distance(gp[e2]) < 150 and r.name != "(unnamed)" and gn[e2] == r.name: chk.append(f"close_outlet:{e2}")
                if g2.area > ae * 1.005 and inter >= 0.98 * ae: chk.append(f"nested_in:{e2}")
                elif abs(g2.area - ae) <= 0.005 * ae and inter >= 0.9 * ae and e2 < e: chk.append(f"same_area_as:{e2}")
            if (g.name == r.name).sum() > 1 and r.name != "(unnamed)": chk.append("same_name_twice")
            cand = [k for k in tree.query(ge, predicate="intersects") if idx[k] in stat_ezg]
            sub = [idx[k] for k in cand if (idx[k] == e) or (geoms[k].area >= 0.5 * ae and ge.intersection(geoms[k]).area >= 0.98 * geoms[k].area)]
            ss = S[S.EZGNR.isin(sub)]
            has_lake_inside = any(pos.get(le) is not None and idx[pos[le]] != e and ge.contains(geoms[pos[le]].representative_point()) for le in lake_ezgs)
            if has_lake_inside: chk.append("contains_lake")
            rows.append(dict(lake=lake, lake_km2=round(r.lake_km2, 2), EZGNR=e, river=r.name, area_km2=round(r.area_km2, 3), outlet_x=r.geometry.x, outlet_y=r.geometry.y, link="adjacent" if r.dist_m <= 60 else "gap_60_1000m",
                             dist_to_lake_m=round(r.dist_m, 1), q_station=";".join(map(str, ss.station)), wt_station=";".join(map(str, ss[ss.wt].station)),
                             q_measured=len(ss) > 0, wt_measured=bool(ss.wt.any()), in_national_model=e in ids,
                             model_q_mean_m3s=round(float(Q.q_mean.get(e, np.nan)), 3), check=" ".join(chk)))
    R = pd.DataFrame(rows)
    pts = gpd.GeoSeries(gpd.points_from_xy(R.outlet_x, R.outlet_y), crs=2056).to_crs(4326)
    R["lon"] = pts.x.round(5); R["lat"] = pts.y.round(5)      # WGS84, place where the discharge and temperature of an ungauged inflow are predicted (outlet of its catchment)
    # `distinct` = False for a catchment nested in another inflow, or for the smaller of two same-name outlets within 150 m (duplicates of one river mouth)
    ar = R.set_index("EZGNR").area_km2; dd = R.groupby("EZGNR").dist_to_lake_m.min()
    # two outlets of the same river with the same catchment area (BAFU keeps one object per reach): keep the one nearest to the lake
    loser = set()
    for r_ in R.itertuples():
        for c in r_.check.split():
            if c.startswith("same_area_as"):
                e2 = int(c.split(":")[1]); loser.add(max((dd[r_.EZGNR], r_.EZGNR), (dd[e2], e2))[1])
    # rivers that the distance rule takes for inflows but that are not (checked by hand on the map and from the river names)
    NOT_INFLOW = {194165: "Sihl: joins the Limmat below the outlet of Zuerichsee, does not enter the lake",
                  178103: "Alp: joins the Sihl, entry into Sihlsee not confirmed"}
    R["not_inflow_reason"] = R.EZGNR.map(NOT_INFLOW)
    def distinct(r):
        if r.EZGNR in loser or r.EZGNR in NOT_INFLOW: return False
        for c in r.check.split():
            if c.startswith("nested_in"): return False
            if c.startswith("close_outlet") and ar[int(c.split(":")[1])] > r.area_km2: return False
        return True
    R["distinct"] = R.apply(distinct, axis=1)
    R = R.sort_values(["lake_km2", "lake", "area_km2"], ascending=[False, True, False])
    R.to_csv(os.path.join(OUT, f"lake_inflows_{DATE}.csv"), index=False)
    RD = R[R.distinct]
    summ = RD.groupby("lake").agg(lake_km2=("lake_km2", "first"), inflows=("distinct", "sum"), flagged=("check", lambda s: (s != "").sum()),
                                 no_q=("q_measured", lambda s: 0), no_wt=("wt_measured", lambda s: 0)).sort_values("lake_km2", ascending=False)
    summ["no_q"] = RD[~RD.q_measured].groupby("lake").size(); summ["no_wt"] = RD[~RD.wt_measured].groupby("lake").size(); summ = summ.fillna(0).astype({"no_q": int, "no_wt": int})
    summ.to_csv(os.path.join(OUT, f"lake_inflows_summary_{DATE}.csv"))
    print(len(R), "inflows,", R.lake.nunique(), "lakes;", (R.check != "").sum(), "flagged;", (~R.q_measured).sum(), "without Q;", (~R.wt_measured).sum(), "without T")
    return R

if __name__ == "__main__":
    main()
