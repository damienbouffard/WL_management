"""Independent test of the national models at the Vaud stations (data/Level0/vhv_vaud, src/download_vhv.py).

These stations were not used to train the regional discharge model A (trained on BAFU stations) nor the temperature model C: the comparison is a blind test.
Each station is matched to a BAFU catchment: the smallest catchment (>= 5 km2) that contains the station (150 m tolerance) and whose river name equals the station river name;
if no name matches, the smallest containing catchment is taken and flagged. Daily values of the export are stamped at the END of the day: date = stamp - 1 day.
Outputs: data/Level2/vhv_vaud/vhv_match_2026-12-25.csv, vhv_scores_2026-12-25.csv; figures/vhv_stations_test.png
"""
import re, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
D0 = ROOT / "data/Level0/vhv_vaud"; N = ROOT / "data/Level2/national"; OUT = ROOT / "data/Level2/vhv_vaud"; OUT.mkdir(exist_ok=True)
DATE = "2026-12-25"
NOT_SAME_RIVER = {"GR6"}      # Grenet 6 (18.9 km2) fell on the Forestay catchment of similar area; no catchment of the Grenet matches


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\b(la|le|les|l|du|de|des|ruisseau)\b", " ", s); return re.sub(r"[^a-z0-9]+", " ", s).strip()


def read(f):
    d = pd.read_csv(f, sep=";", skiprows=1); v = pd.to_numeric(d.iloc[:, -1], errors="coerce")
    t = pd.to_datetime(d["ISO Date"], utc=True).dt.tz_convert("Europe/Zurich").dt.tz_localize(None).dt.normalize() - pd.Timedelta(days=1)
    return pd.Series(v.to_numpy(), index=t).dropna()


st = pd.read_csv(sorted(D0.glob("stations_*.csv"))[-1])
E = gpd.read_file(ROOT / "data/Level1/catchments/ezg_all.gpkg").set_index("EZGNR")
O = pd.read_csv(N / "catchment_outlets_2026-12-25.csv").set_index("EZGNR")
ids = pd.read_csv(N / "ids.csv"); col = {e: i for i, e in enumerate(ids.EZGNR)}
E = E[E.index.isin(ids.EZGNR)]      # catchments of the national run
def sheet(sid, code):
    """Coordinates (LV95) and catchment area of the station sheet (PDF), if it was downloaded."""
    import pymupdf
    f = D0 / "fiches" / f"{sid}_{code}_fiche.pdf"
    if not f.exists(): return None
    t = " ".join(pymupdf.open(f)[0].get_text().split())
    c = re.search(r"Coordonn[ée]es\s*:\s*([\d’'\s]+)/([\d’'\s]+)", t); a = re.search(r"Surface\s*:\s*([\d.,]+)\s*km", t)
    if not (c and a): return None
    num = lambda x: float(re.sub(r"[^\d]", "", x))
    return dict(x=num(c.group(1)), y=num(c.group(2)), area=float(a.group(1).replace(",", ".")))


pts = gpd.GeoSeries(gpd.points_from_xy(st.lon, st.lat), crs=4326).to_crs(2056)
match = []
for (_, r), p in zip(st.iterrows(), pts):
    sh = sheet(r.id, r.code); riv = norm(r["name"].split(",")[0])
    if sh: p = gpd.points_from_xy([sh["x"]], [sh["y"]])[0]
    cand = E[E.geometry.distance(p) <= 150]
    cand = cand.assign(river=O.river.reindex(cand.index).fillna("").map(norm))
    base = dict(code=r.code, sheet_area_km2=sh["area"] if sh else np.nan)
    if sh and sh["area"] < 5: match.append({**base, "EZGNR": np.nan, "flag": "excluded: station catchment < 5 km2 (small stream, not in the national run)"}); continue
    if cand.empty: match.append({**base, "EZGNR": np.nan, "flag": "no catchment >= 5 km2 at the station"}); continue
    if sh:    # best area agreement among the catchments that contain the station; same river name wins a tie
        cand = cand.assign(ratio=cand.area_km2 / sh["area"], same=(cand.river == riv)); cand["score"] = np.abs(np.log(cand.ratio)) - 0.1 * cand.same
        e = cand.score.idxmin(); ra = float(cand.ratio[e])
        if r.code in NOT_SAME_RIVER: ra = np.nan
        flag = "excluded: catchment of another river (checked by hand)" if r.code in NOT_SAME_RIVER else "reliable: area within 25 %" if 0.8 <= ra <= 1.25 else "area differs 25-50 %" if 0.67 <= ra <= 1.5 else "excluded: area differs > 50 %"
    else:
        m = cand[cand.river == riv]; e = (m if not m.empty else cand).area_km2.idxmin(); ra = np.nan; flag = "no station sheet: match by river name only"
    ox, oy = O.outlet_x.get(e, np.nan), O.outlet_y.get(e, np.nan)
    match.append({**base, "EZGNR": e, "catchment_river": O.river.get(e, ""), "area_km2": round(E.area_km2[e], 1), "area_ratio": round(ra, 2) if ra == ra else np.nan, "flag": flag,
                  "outlet_dist_m": round(float(np.hypot(p.x - ox, p.y - oy))) if ox == ox else np.nan})
M = st.merge(pd.DataFrame(match), on="code"); M.to_csv(OUT / f"vhv_match_{DATE}.csv", index=False)
q = pd.DataFrame(np.load(N / "q_sim_v5.npy", mmap_mode="r")[:, :], index=pd.to_datetime(pd.read_csv(N / "dates.csv")["date"]), columns=ids.EZGNR) if False else None
Qs = np.load(N / "q_sim_v5.npy", mmap_mode="r"); qd = pd.to_datetime(pd.read_csv(N / "dates.csv")["date"])
Ts = np.load(N / "wt_v3n.npy", mmap_mode="r"); td = pd.to_datetime(pd.read_csv(N / "wt_v3n_dates.csv")["date"])
rows = []
for r in M.itertuples():
    if r.EZGNR != r.EZGNR or str(r.flag).startswith("excluded"): continue
    c = col[int(r.EZGNR)]; row = dict(code=r.code, name=r.name, EZGNR=int(r.EZGNR), area_km2=r.area_km2, sheet_area_km2=r.sheet_area_km2, area_ratio=r.area_ratio, flag=r.flag, outlet_dist_m=r.outlet_dist_m)
    f = D0 / f"{r.id}_{r.code}_Q_daily.csv"
    if f.exists():
        o = read(f); m = pd.Series(Qs[:, c], index=qd).reindex(o.index); ok = o.index[(m.notna()) & (o.index >= "1999-01-01")]; o, m = o[ok], m[ok]
        if len(o) >= 365:
            lo, lm = np.log(o + 0.01 * o.mean()), np.log(m + 0.01 * o.mean())
            row.update(q_days=len(o), q_from=str(o.index.min().date()), q_to=str(o.index.max().date()), q_obs_mean=o.mean(), q_mod_mean=m.mean(), q_bias_pct=100 * (m.mean() / o.mean() - 1),
                       q_nse=1 - ((o - m) ** 2).sum() / ((o - o.mean()) ** 2).sum(), q_nse_log=1 - ((lo - lm) ** 2).sum() / ((lo - lo.mean()) ** 2).sum(), q_corr=np.corrcoef(o, m)[0, 1])
    f = D0 / f"{r.id}_{r.code}_T_daily.csv"
    if f.exists():
        o = read(f); m = pd.Series(Ts[:, c], index=td).reindex(o.index).dropna(); o = o.reindex(m.index).dropna(); m = m.reindex(o.index)
        if len(o) >= 200: row.update(t_days=len(o), t_rmse=float(np.sqrt(((o - m) ** 2).mean())), t_bias=float((m - o).mean()))
    rows.append(row)
S = pd.DataFrame(rows); S.round(3).to_csv(OUT / f"vhv_scores_{DATE}.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(M[["code", "EZGNR", "catchment_river", "sheet_area_km2", "area_km2", "area_ratio", "flag"]].to_string())
print(S[["code", "area_km2", "q_days", "q_from", "q_to", "q_obs_mean", "q_mod_mean", "q_bias_pct", "q_nse", "q_nse_log", "t_days", "t_rmse", "t_bias"]].round(2).to_string())
g = S.dropna(subset=["q_nse"])
rel = g[g.flag.str.startswith("reliable")]; print("RELIABLE matches:", len(rel), "median NSE", round(rel.q_nse.median(), 2), "log", round(rel.q_nse_log.median(), 2), "|bias|", round(rel.q_bias_pct.abs().median(), 1), "; T:", rel.dropna(subset=["t_rmse"]).t_rmse.median().round(2), len(rel.dropna(subset=["t_rmse"])))
print("discharge: n", len(g), "median NSE", round(g.q_nse.median(), 2), "median log NSE", round(g.q_nse_log.median(), 2), "median |bias| %", round(g.q_bias_pct.abs().median(), 1))
t = S.dropna(subset=["t_rmse"]); print("temperature: n", len(t), "median RMSE", round(t.t_rmse.median(), 2), "median bias", round(t.t_bias.median(), 2))
fig, ax = plt.subplots(1, 3, figsize=(12, 4))
ax[0].scatter(g.q_obs_mean, g.q_mod_mean, c="#1b6ca8"); mx = max(g.q_obs_mean.max(), g.q_mod_mean.max()) * 1.1; ax[0].plot([0.02, mx], [0.02, mx], "k--", lw=0.8); ax[0].set_xscale("log"); ax[0].set_yscale("log")
for _, r in g.iterrows(): ax[0].annotate(r.code, (r.q_obs_mean, r.q_mod_mean), fontsize=7)
ax[0].set_xlabel("observed mean flow (m$^3$/s)"); ax[0].set_ylabel("model A mean flow (m$^3$/s)"); ax[0].set_title("Mean flow")
g2 = g.sort_values("q_nse"); ax[1].barh(g2.code, g2.q_nse, color="#1b6ca8"); ax[1].axvline(0.70, color="#c0392b", ls="--", lw=1); ax[1].set_title("NSE of model A (red: median at BAFU test stations 0.70)"); ax[1].set_xlim(min(-0.5, g2.q_nse.min()), 1)
t2 = t.sort_values("t_rmse"); ax[2].barh(t2.code, t2.t_rmse, color="#c0392b"); ax[2].set_title("Temperature RMSE (deg C), model C national"); 
for a in ax[1:]: a.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig(ROOT / "figures/vhv_stations_test.png", dpi=140)
