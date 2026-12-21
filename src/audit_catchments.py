"""Audit of every catchment used in the project (stations, lakes, links, lake systems).

Checks (results in data/Level2/catchment_audit/ and printed):
 1. station catchment area vs the CAMELS-CH area of the same BAFU gauge (independent source), match distance, link quality;
 2. lake catchment area vs CAMELS-CH lake gauge area;
 3. polygon validity and area recomputed from the polygon vs the stored area;
 4. nesting: for each station the smallest other station catchment that contains it, compared with the downstream link of the dashboard (no cycles, area increases);
 5. lake gauged lists: stations that are nested in each other (double counting in R_hat) and stations outside the lake basin;
 6. lake basins: containment of lake basins in each other (derives the lake chain Murten -> Neuchatel -> Biel, Walensee -> Zuerich, ...) and comparison with the chain coded in the dashboard;
 7. outflow stations: correlation and mean ratio of the observed outflow with the outflow reconstructed from the balance (R_hat - A dh/dt + (P - E) A).
Usage: python src/audit_catchments.py CAMELS_TOPO_CSV
"""
import json
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/Level2/catchment_audit"; OUT.mkdir(parents=True, exist_ok=True)
lines = []


def say(*a):
    t = " ".join(str(x) for x in a); print(t); lines.append(t)


def main(camels_csv):
    sc = pd.read_csv(ROOT / "data/Level1/catchments/station_catchments.csv", dtype={"station": str})
    poly = gpd.read_file(ROOT / "data/Level1/catchments/station_catchments.gpkg"); poly["station"] = poly.station.astype(str); poly = poly.set_index("station")
    cam = pd.read_csv(camels_csv, dtype={"gauge_id": str}, comment="#", encoding="latin-1").set_index("gauge_id")
    lc = pd.read_csv(ROOT / "data/Level1/catchments/lake_catchments.csv")
    ezg = gpd.read_file(ROOT / "data/Level1/catchments/ezg_all.gpkg").set_index("EZGNR")
    sites = {s["id"]: s for s in json.loads((ROOT / "data/Level2/dashboard_v2/sites.json").read_text())["rows"]}

    say("## 1. Station catchments vs CAMELS-CH area")
    m = sc.set_index("station").join(cam[["area"]].rename(columns={"area": "area_camels"}), how="inner")
    m["ratio"] = m.area_km2 / m.area_camels
    bad = m[(m.ratio < 0.95) | (m.ratio > 1.05)]
    say(f"stations: {len(sc)}; with CAMELS area: {len(m)}; median ratio {m.ratio.median():.3f}; |ratio-1|<5 %: {int(((m.ratio-1).abs() < .05).sum())}; flagged: {len(bad)}")
    say(f"link quality: {sc.link_quality.value_counts().to_dict()}; outlet distance max {sc.dist_m.max():.0f} m, median {sc.dist_m.median():.0f} m")
    bad[["label", "area_km2", "area_camels", "ratio", "dist_m", "link_quality"]].round(3).to_csv(OUT / "stations_area_mismatch.csv"); say(bad[["label", "area_km2", "area_camels", "ratio", "dist_m"]].round(2).to_string())
    chk = sc[sc.link_quality != "good"]; chk[["station", "label", "dist_m", "name_match", "area_km2"]].to_csv(OUT / "stations_link_check.csv", index=False)

    say("\n## 2. Lake catchments vs CAMELS-CH lake gauges")
    names = {"Léman": "Léman", "Lac de Neuchâtel": "Neuchâtel", "Murtensee": "Murten", "Bielersee": "Biel", "Thunersee": "Thun", "Brienzersee": "Brienz", "Vierwaldstättersee": "Vierwald", "Zugersee": "Zug", "Zürichsee": "Zürich", "Walensee": "Walen", "Lago Maggiore": "Maggiore", "Lago di Lugano": "Lugano", "Sempachersee": "Sempach", "Hallwilersee": "Hallwil", "Baldeggersee": "Baldegg"}
    cl = cam[cam.water_body_type == "lake"]
    rows = []
    for _, r in lc.iterrows():
        k = names.get(r.lake)
        c = cl[cl.gauge_name.str.contains(k, case=False, na=False)] if k else cl.iloc[0:0]
        rows.append(dict(lake=r.lake, ours=r.catchment_km2, camels=float(c.area.iloc[0]) if len(c) else np.nan, gauged_km2=r.gauged_km2, coverage=r.gauged_km2 / r.catchment_km2))
    lk = pd.DataFrame(rows); lk["ratio"] = lk.ours / lk.camels; say(lk.round(3).to_string()); lk.round(3).to_csv(OUT / "lakes_area.csv", index=False)
    say("(Lake basins with a ratio far from 1 have a different outlet definition: CAMELS measures at the lake gauge, BAFU at the lake outlet; Lugano and Maggiore include Italian parts.)")

    say("\n## 3. Polygon validity")
    inv = poly[~poly.geometry.is_valid]; a = poly.geometry.area / 1e6
    d = (a / poly.area_km2 - 1).abs()
    say(f"invalid polygons: {len(inv)}; stored area differs from the polygon area by > 2 %: {int((d > .02).sum())} ({', '.join(poly.index[d > .02][:10])})")

    say("\n## 4. Nesting and downstream links")
    P = poly.geometry.buffer(0); A = poly.area_km2
    contain = {}
    for s in P.index:
        best, ba = None, 1e18
        for t in P.index:
            if s == t or A[t] <= A[s] * 1.0001:
                continue
            if P[t].buffer(50).contains(P[s]) or P[t].intersection(P[s]).area > 0.98 * P[s].area:
                if A[t] < ba: best, ba = t, A[t]
        contain[s] = best
    n_diff = 0; cyc = 0; areas_bad = 0; diffs = []
    for s, best in contain.items():
        dn = sites.get(s, {}).get("down")
        if dn != best: n_diff += 1; diffs.append((s, sc.set_index('station').label.get(s), best, dn))
        if dn and sites[dn]["area"] and sites[s]["area"] and sites[dn]["area"] < sites[s]["area"]: areas_bad += 1
    for s in sites:
        seen, c = set(), s
        while c and sites.get(c, {}).get("kind") == "river" and sites[c].get("down"):
            if c in seen: cyc += 1; break
            seen.add(c); c = sites[c]["down"]
    say(f"stations with a containing station catchment: {sum(v is not None for v in contain.values())}/{len(contain)}; dashboard downstream link differs from the geometric one: {n_diff}; cycles: {cyc}; downstream area smaller than own: {areas_bad}")
    pd.DataFrame(diffs, columns=["station", "label", "geometric_down", "dashboard_down"]).to_csv(OUT / "down_link_differences.csv", index=False)

    say("\n## 5. Lake gauged lists (double counting and stations outside the basin)")
    for _, r in lc.iterrows():
        st = [x for x in str(r.stations).split(";") if x and x != "nan"]
        if not st: continue
        nested = [(a_, b_) for a_ in st for b_ in st if a_ != b_ and a_ in P.index and b_ in P.index and P[a_].intersection(P[b_]).area > 0.98 * P[a_].area and A[a_] < A[b_]]
        outside = []
        if r.EZGNR in ezg.index:
            B = ezg.geometry[r.EZGNR].buffer(0)
            outside = [x for x in st if x in P.index and B.intersection(P[x]).area < 0.9 * P[x].area]
        ov = sum(A[x] for x in st if x in A.index) - (P[[x for x in st if x in P.index]].unary_union.area / 1e6 if st else 0)
        say(f"{r.lake:20s} n={len(st)} nested pairs={nested} outside basin={outside} overlap={ov:.1f} km2")

    say("\n## 6. Lake basin containment (derived lake chain)")
    B = {r.lake: ezg.geometry[r.EZGNR].buffer(0) for _, r in lc.iterrows() if r.EZGNR in ezg.index}
    chain = {}
    for a_, ga in B.items():
        best, ba = None, 1e18
        for b_, gb in B.items():
            if a_ == b_ or gb.area <= ga.area: continue
            if gb.intersection(ga).area > 0.95 * ga.area and gb.area < ba: best, ba = b_, gb.area
        chain[a_] = best
        say(f"{a_:20s} basin {ga.area/1e6:8.1f} km2 contained in the basin of: {best}")
    pd.Series(chain).to_csv(OUT / "lake_chain_geometric.csv")

    say("\n## 7. Outflow stations vs reconstruction from the balance")
    bal = pd.read_csv(ROOT / "data/Level2/lake_balance_daily.csv", parse_dates=["date"])
    for lake, s in sites.items():
        if s["kind"] != "lake" or not s.get("out_site"): continue
        g = bal[bal.lake == s["name"]].set_index("date"); w = pd.DataFrame({"obs": g.qout_obs, "rec": g.qout_reconstructed}).dropna().resample("W").mean().dropna()
        if len(w) < 30: say(f"{s['name']:20s} not enough reconstructed outflow"); continue
        say(f"{s['name']:20s} out station {s['out_site']}: weekly corr {w.obs.corr(w.rec):.2f}, mean obs/rec {w.obs.mean()/w.rec.mean():.2f}")

    say("\n## 8. National model (all stations, including those outside the training domain) vs observed long-term mean, 1999-2025")
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "src"))
    from water_balance import read_station
    N = ROOT / "data/Level2/national"; ids = pd.read_csv(N / "ids.csv"); dates = pd.to_datetime(pd.read_csv(N / "dates.csv").iloc[:, 0])
    qs = np.load(N / "q_sim_v5.npy", mmap_mode="r"); col = {int(e): i for i, e in enumerate(ids.EZGNR)}
    dom = pd.read_csv(ROOT / "data/Level1/station_domain.csv", dtype={"station": str}).set_index("station")
    rows = []
    for no, r in sc.set_index("station").iterrows():
        o = read_station(no, "Q") if True else None
        if o is None or int(r.EZGNR) not in col: continue
        o = o.reindex(dates).loc[:"2025-12-31"]; mq = pd.Series(np.asarray(qs[:, col[int(r.EZGNR)]]), index=dates)
        ok = o.notna()
        if ok.sum() < 3 * 365: continue
        rows.append(dict(station=no, label=r.label, area=r.area_km2, obs_mean=o[ok].mean(), mod_mean=mq[ok].mean(), ratio=mq[ok].mean() / o[ok].mean(), in_domain=bool(dom.dom_C.get(no, False))))
    nm = pd.DataFrame(rows); nm.round(3).to_csv(OUT / "national_vs_observed.csv", index=False)
    for k, g in nm.groupby("in_domain"):
        say(f"in training domain = {k}: n={len(g)}, median ratio model/obs {g.ratio.median():.2f}, within +-20 %: {int(((g.ratio-1).abs() < .2).sum())}, ratio > 1.5: {int((g.ratio > 1.5).sum())}, ratio < 0.67: {int((g.ratio < .67).sum())}")
    say("Largest catchments (area > 3000 km2):"); say(nm[nm.area > 3000].sort_values("area").round(2)[["label", "area", "obs_mean", "mod_mean", "ratio", "in_domain"]].to_string(index=False))

    say("\n## 9. Upstream-downstream consistency of observed and modelled mean flow")
    mm = nm.set_index("station"); viol_o = viol_m = n = 0; lst = []
    for s_, best in contain.items():
        if best is None or s_ not in mm.index or best not in mm.index: continue
        n += 1; a_, b_ = mm.loc[s_], mm.loc[best]
        if b_.obs_mean < 0.9 * a_.obs_mean: viol_o += 1; lst.append((s_, a_.label, best, b_.label, round(a_.obs_mean, 1), round(b_.obs_mean, 1), "observed"))
        if b_.mod_mean < 0.98 * a_.mod_mean: viol_m += 1
    say(f"nested pairs checked: {n}; downstream observed mean < 90 % of upstream (diversions, hydropower, karst): {viol_o}; downstream modelled mean < 98 % of upstream: {viol_m}")
    pd.DataFrame(lst, columns=["up", "up_label", "down", "down_label", "up_mean", "down_mean", "kind"]).to_csv(OUT / "nested_flow_violations.csv", index=False)
    (OUT / "audit.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1])
