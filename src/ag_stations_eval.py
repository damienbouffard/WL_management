"""Blind test of the national models at the Aargau-service stations (data/Level2/ag_hydrometrie, src/download_ag.py).

None of these stations was used to train model A (discharge, BAFU stations) nor model C (river temperature), so the comparison is a blind test.
Matching (as for Vaud, src/vhv_stations_eval.py): station (LV95 from data/Level0/ag_hydrometrie/stations_meta_2026-12-26.csv) -> BAFU catchment
(>= 5 km2) within 150 m of the station whose area is closest to the area of the station sheet; "reliable" = ratio 0.8-1.25, same river name wins a tie.
Models compared: Q v5 / v6 (v6 trained with the Vaud stations), T v3n / v4n. Outputs:
  data/Level2/ag_hydrometrie/ag_match_2026-12-26.csv, ag_scores_2026-12-26.csv ; figures/ag_stations_test.png
Run from the project root: python src/ag_stations_eval.py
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
N = ROOT / "data/Level2/national"; D2 = ROOT / "data/Level2/ag_hydrometrie"
DATE = "2026-12-26"


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().replace("ue", "u").replace("oe", "o").replace("ae", "a")
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


meta = pd.read_csv(ROOT / "data/Level0/ag_hydrometrie/stations_meta_2026-12-26.csv", sep=";")
have = {p.name.split("_")[0] + "_" + p.name.split("_")[1] for p in D2.glob("*_daily.csv")}
meta = meta[meta.station_no.isin(have)].reset_index(drop=True)
E = gpd.read_file(ROOT / "data/Level1/catchments/ezg_all.gpkg").set_index("EZGNR")
O = pd.read_csv(N / "catchment_outlets_2026-12-25.csv").set_index("EZGNR")
ids = pd.read_csv(N / "ids.csv"); col = {e: i for i, e in enumerate(ids.EZGNR)}
E = E[E.index.isin(ids.EZGNR)]

match = []
for r in meta.itertuples():
    p = gpd.points_from_xy([r.E_LV95], [r.N_LV95])[0]
    cand = E[E.geometry.distance(p) <= 150]
    base = dict(station_no=r.station_no, river=r.river, name=r.name, owner=r.owner, sheet_area_km2=r.area_km2)
    if cand.empty:
        match.append({**base, "EZGNR": np.nan, "flag": "no catchment >= 5 km2 at the station"}); continue
    riv = norm(r.river)
    cand = cand.assign(river=O.river.reindex(cand.index).fillna("").map(norm))
    cand = cand.assign(ratio=cand.area_km2 / r.area_km2, same=(cand.river == riv))
    cand["score"] = np.abs(np.log(cand.ratio)) - 0.1 * cand.same
    e = cand.score.idxmin(); ra = float(cand.ratio[e])
    flag = "reliable: area within 25 %" if 0.8 <= ra <= 1.25 else "area differs 25-50 %" if 0.67 <= ra <= 1.5 else "excluded: area differs > 50 %"
    ox, oy = O.outlet_x.get(e, np.nan), O.outlet_y.get(e, np.nan)
    match.append({**base, "EZGNR": e, "catchment_river": O.river.get(e, ""), "area_km2": round(E.area_km2[e], 1), "area_ratio": round(ra, 2), "flag": flag,
                  "outlet_dist_m": round(float(np.hypot(p.x - ox, p.y - oy))) if ox == ox else np.nan})
M = pd.DataFrame(match); M.to_csv(D2 / f"ag_match_{DATE}.csv", index=False)

qd = pd.to_datetime(pd.read_csv(N / "dates.csv")["date"]); td = pd.to_datetime(pd.read_csv(N / "wt_v3n_dates.csv")["date"])
Q = {v: np.load(N / f"q_sim_{v}.npy", mmap_mode="r") for v in ("v5", "v6")}
T = {v: np.load(N / f"{f}.npy", mmap_mode="r") for v, f in (("v3n", "wt_v3n"), ("v4n", "wt_v4n"))}


def obs(code, var):
    f = next(iter(D2.glob(f"{code}_*_{var}_daily.csv")), None)
    return None if f is None else pd.read_csv(f, index_col=0, parse_dates=True).value.dropna()


rows = []
for r in M.itertuples():
    if r.EZGNR != r.EZGNR or str(r.flag).startswith("excluded"): continue
    c = col[int(r.EZGNR)]; row = dict(station_no=r.station_no, river=r.river, name=r.name, EZGNR=int(r.EZGNR), area_km2=r.area_km2, sheet_area_km2=r.sheet_area_km2, area_ratio=r.area_ratio, flag=r.flag)
    o = obs(r.station_no, "Q")
    if o is not None:
        for v, arr in Q.items():
            m = pd.Series(arr[:, c], index=qd).reindex(o.index); ok = o.index[m.notna() & (o.index >= "1999-01-01")]; oo, mm = o[ok], m[ok]
            if len(oo) >= 365:
                lo, lm = np.log(oo + 0.01 * oo.mean()), np.log(mm + 0.01 * oo.mean())
                row.update({"q_days": len(oo), "q_obs_mean": oo.mean(), f"q_{v}_bias_pct": 100 * (mm.mean() / oo.mean() - 1),
                            f"q_{v}_nse": 1 - ((oo - mm) ** 2).sum() / ((oo - oo.mean()) ** 2).sum(), f"q_{v}_nse_log": 1 - ((lo - lm) ** 2).sum() / ((lo - lo.mean()) ** 2).sum()})
    o = obs(r.station_no, "T")
    if o is not None:
        for v, arr in T.items():
            m = pd.Series(arr[:, c], index=td).reindex(o.index).dropna(); oo = o.reindex(m.index).dropna(); mm = m.reindex(oo.index)
            if len(oo) >= 200:
                warm = oo > 18
                row.update({"t_days": len(oo), f"t_{v}_rmse": float(np.sqrt(((oo - mm) ** 2).mean())), f"t_{v}_bias": float((mm - oo).mean()),
                            f"t_{v}_bias_warm": float((mm - oo)[warm].mean()) if warm.sum() > 20 else np.nan, "t_warm_days": int(warm.sum())})
    rows.append(row)
S = pd.DataFrame(rows); S.round(3).to_csv(D2 / f"ag_scores_{DATE}.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print(M[["station_no", "river", "name", "sheet_area_km2", "area_km2", "area_ratio", "catchment_river", "flag"]].to_string())
print(S[["station_no", "river", "area_km2", "q_days", "q_obs_mean", "q_v5_bias_pct", "q_v5_nse", "q_v5_nse_log", "q_v6_nse", "t_days", "t_v3n_rmse", "t_v3n_bias", "t_v3n_bias_warm", "t_v4n_rmse", "t_v4n_bias_warm"]].round(2).to_string())
rel = S[S.flag.str.startswith("reliable")]
for name, d in (("all matched", S), ("reliable", rel)):
    g = d.dropna(subset=["q_v5_nse"]); t = d.dropna(subset=["t_v3n_rmse"])
    print(f"{name}: Q n={len(g)} median NSE v5 {g.q_v5_nse.median():.2f} v6 {g.q_v6_nse.median():.2f} logNSE {g.q_v5_nse_log.median():.2f} |bias| {g.q_v5_bias_pct.abs().median():.0f} %;"
          f" T n={len(t)} RMSE v3n {t.t_v3n_rmse.median():.2f} v4n {t.t_v4n_rmse.median():.2f} bias {t.t_v3n_bias.median():.2f} warm bias {t.t_v3n_bias_warm.median():.2f}")
fig, ax = plt.subplots(1, 3, figsize=(13, 4.5))
g = S.dropna(subset=["q_v5_nse"]).sort_values("q_v5_nse"); ax[0].barh(g.station_no + " " + g.river, g.q_v5_nse, color=np.where(g.flag.str.startswith("reliable"), "#1b6ca8", "#9bbcd8"))
ax[0].axvline(0.70, color="#c0392b", ls="--", lw=1); ax[0].set_title("Model A NSE (dark: area within 25 %)"); ax[0].set_xlim(min(-0.5, g.q_v5_nse.min()), 1)
t = S.dropna(subset=["t_v3n_rmse"]).sort_values("t_v3n_rmse"); ax[1].barh(t.station_no + " " + t.river, t.t_v3n_rmse, color="#c0392b"); ax[1].set_title("Model C RMSE (deg C)")
tw = S.dropna(subset=["t_v3n_bias_warm"]); ax[2].scatter(tw.t_v3n_bias_warm, tw.t_v4n_bias_warm, c="#c0392b"); ax[2].plot([-4, 2], [-4, 2], "k--", lw=0.8)
ax[2].set_xlabel("bias, T > 18 deg C, v3n"); ax[2].set_ylabel("bias, T > 18 deg C, v4n"); ax[2].set_title("Warm-water bias (model - obs)")
for a in ax[:2]: a.tick_params(labelsize=6)
fig.tight_layout(); fig.savefig(ROOT / "figures/ag_stations_test.png", dpi=140)
