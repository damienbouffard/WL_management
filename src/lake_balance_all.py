"""Water balance of every lake of the table with modelled inflow (generic pipeline).

For a lake with total catchment C (BAFU 'Gesamteinzugsgebiet' of the lake polygon):
    R_hat(t) = sum over the maximal gauged station catchments inside C of Q_obs
               + [ Qnat(C) - sum of Qnat(those catchments) ]          Qnat = regional model v3 (natural flow)
and the balance from observations (lake level h, outflow Qout, rain P on the lake, evaporation E):
    R_obs(t) = A dh/dt + Qout + (E - P) A          (river inflow, rain and evaporation removed)
Skill = comparison of R_hat and R_obs (weekly means) for lakes with a verified outflow station. For lakes without outflow
observation (Neuchâtel, Murten, Maggiore, Zug, ...) the outflow is reconstructed:  Qout_hat = R_hat - A dh/dt + (P - E) A.
Needs: data/Level2/national/q_sim.npy (national_predict.py), lake_evaporation_daily.csv (lake_evaporation.py).
Outputs: data/Level2/lake_balance_daily.csv (long), data/Level2/lake_balance_skill.csv, data/Level1/catchments/lake_catchments.csv, figures/lake_balance_skill.png
Run from the project root: python src/lake_balance_all.py
"""
import glob
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd
import shapely
import xarray as xr
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parent))
from water_balance import read_station

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
CAT = ROOT / "data/Level1/catchments"
# lake -> (BAFU level stations, outflow station or None, polygon names in the BAFU lake layer)
LAKES = {
    "Léman": ([2026, 2027, 2028], 2606, ["Le Léman"]), "Lac de Neuchâtel": ([2642, 2154], None, ["Lac de Neuchâtel"]),
    "Bielersee": ([2208], 2029, ["Bielersee"]), "Murtensee": ([2004], None, ["Murtensee"]), "Thunersee": ([2093], 2030, ["Thunersee"]),
    "Brienzersee": ([2023], 2457, ["Brienzersee"]), "Vierwaldstättersee": ([2207, 2025], 2152, ["Vierwaldstättersee"]),
    "Zugersee": ([2017], 2125, ["Zugersee"]), "Zürichsee": ([2209], 2099, ["Zürichsee"]), "Walensee": ([2118], 2104, ["Walensee"]),
    "Lago di Lugano": ([2021, 2101], 2167, ["Lago di Lugano"]), "Lago Maggiore": ([2022, 2074], None, ["Lago Maggiore"]),
    "Sempachersee": ([2168], None, ["Sempacher See"]), "Hallwilersee": ([2097], None, ["Hallwilersee"]), "Baldeggersee": ([2137], None, ["Baldegger See"]),
    "Ägerisee": ([2031], None, ["Aegerisee"]), "Sarnersee": ([2088], 2102, ["Sarnersee"]), "Lac de Joux": ([2007], None, ["Lac de Joux"]),
}
area_tab = pd.read_csv(ROOT / "data/Level1/lakes_bafu_stations.csv").set_index("lake")["area_km2"]
AREA_NAME = {"Léman": "Lac Léman", "Sempachersee": "Sempachersee"}

# ---- geometry: lake polygons, total catchment, maximal gauged station catchments inside
lk = gpd.read_file(CAT / "lakes.gpkg"); lk["geometry"] = lk.geometry.map(shapely.force_2d)
ez = gpd.read_file(CAT / "ezg_all.gpkg").set_index("EZGNR")
st = gpd.read_file(CAT / "station_catchments.gpkg"); st["geometry"] = st.geometry.map(shapely.force_2d).buffer(0)
meta = pd.read_csv(CAT / "station_catchments.csv", dtype={"station": str}).set_index("station")
st = st[st["station"].map(meta["link_quality"]) == "good"].copy(); st["area"] = st.geometry.area
nm = lk["Gewaessername"].fillna("")
ids = pd.read_csv(ROOT / "data/Level2/national/ids.csv"); col = {e: i for i, e in enumerate(ids.EZGNR)}
import os
Q = np.load(ROOT / "data/Level2/national" / os.environ.get("WL_QSIM", "q_sim_v5.npy"), mmap_mode="r")   # regional model v5 by default; WL_QSIM=q_sim.npy reproduces v3
dates = pd.DatetimeIndex(pd.read_csv(ROOT / "data/Level2/national/dates.csv")["date"])
rows_c = []
for lake, (ls, qo, keys) in LAKES.items():
    polys = lk[nm.map(lambda n: any(k in n for k in keys))]
    polys = polys[polys.EZGNR.isin(ez.index) & polys.EZGNR.isin(col)]
    if polys.empty:
        print("no catchment for", lake); continue
    best = max(polys.EZGNR, key=lambda e: ez.loc[e].geometry.area)
    C = ez.loc[best].geometry.buffer(0)
    out_st = st[st.station == str(qo)] if qo else st.iloc[0:0]
    cand = st[(st.geometry.intersection(C).area / st["area"] > 0.98) & (st["area"] < 0.85 * C.area)]
    if qo:
        cand = cand[cand.station != str(qo)]
    keep = []
    for r in cand.sort_values("area", ascending=False).itertuples():
        if not any(r.geometry.intersection(k.geometry).area / r.area > 0.9 for k in keep):
            keep.append(r)
    rows_c.append(dict(lake=lake, EZGNR=best, catchment_km2=C.area / 1e6, lake_km2=area_tab.get(AREA_NAME.get(lake, lake), np.nan), stations=";".join(k.station for k in keep),
                       gauged_km2=sum(k.area for k in keep) / 1e6))
SUF = os.environ.get("WL_SUFFIX", "")   # e.g. _v6: outputs get this suffix and the shared lake_catchments.csv is not rewritten
cl = pd.DataFrame(rows_c)
if not SUF: cl.to_csv(CAT / "lake_catchments.csv", index=False, float_format="%.2f")
print(cl.round(1).to_string(index=False), flush=True)

# ---- rain on the lakes (RhiresD cells inside the lake polygon)
files = sorted(glob.glob(str(ROOT / "data/Level0/meteoswiss_rhiresd/*.nc")))
g0 = xr.open_dataset(files[0]); xx, yy = np.meshgrid(g0["E"].values, g0["N"].values)
masks = {}
for lake, (_, _, keys) in LAKES.items():
    polys = lk[nm.map(lambda n: any(k in n for k in keys))]
    geom = unary_union(list(polys.geometry))
    sel = shapely.contains_xy(geom, xx, yy)
    if sel.sum() == 0:
        c = geom.centroid; k = np.unravel_index(np.argmin((xx - c.x) ** 2 + (yy - c.y) ** 2), xx.shape); sel[k] = True
    masks[lake] = sel
Pl = {k: [] for k in masks}; pd_ = []
for f in files:
    a = xr.open_dataset(f)["RhiresD"].values; pd_.append(a_t := xr.open_dataset(f)["time"].values)
    for k, m in masks.items():
        Pl[k].append(np.nanmean(a[:, m], axis=1))
Pl = pd.DataFrame({k: np.concatenate(v) for k, v in Pl.items()}, index=pd.DatetimeIndex(np.concatenate(pd_)))

E = pd.read_csv(ROOT / "data/Level2/lake_evaporation_daily.csv", index_col=0, parse_dates=True)
EV_NAME = {"Bodensee Obersee": None}
out, skill = [], []
for r in cl.itertuples():
    ls, qo, _ = LAKES[r.lake]
    A = r.lake_km2 * 1e6
    h = pd.concat([read_station(s, "W").rename(str(s)) for s in ls], axis=1).mean(axis=1)
    dhdt = (h.shift(-1) - h.shift(1)) / (2 * 86400.0)
    idx = dates
    qo_s = read_station(qo, "Q").reindex(idx) if qo else pd.Series(np.nan, index=idx)
    Rhat = pd.Series(0.0, index=idx)
    for s in [x for x in r.stations.split(";") if x]:
        e = int(meta.loc[s, "EZGNR"])
        qobs = read_station(s, "Q").reindex(idx)
        if e in col:
            Rhat = Rhat + qobs - pd.Series(np.asarray(Q[:, col[e]]), index=idx)
        else:
            Rhat = Rhat + qobs * np.nan
    Rhat = Rhat + pd.Series(np.asarray(Q[:, col[r.EZGNR]]), index=idx)
    idx = pd.date_range(dates[0], "2026-12-19"); Rhat = Rhat.reindex(idx); qo_s = read_station(qo, "Q").reindex(idx) if qo else pd.Series(np.nan, index=idx)   # level, outflow and evaporation go beyond the forcing (2025)
    ev = (E[r.lake] if r.lake in E.columns else pd.Series(np.nan, index=idx)).reindex(idx) / 86400 / 1000   # m/s
    pl = Pl[r.lake].reindex(idx)
    clim = pl.groupby(pl.index.dayofyear).transform('mean'); pl = pl.fillna(clim) / 86400 / 1000   # 2026: no RhiresD, day-of-year climatology
    A_dhdt = A * dhdt.reindex(idx)
    Robs = A_dhdt + qo_s + (ev - pl) * A
    Qrec = Rhat - A_dhdt + (pl - ev) * A
    d = pd.DataFrame({"lake": r.lake, "level_m": h.reindex(idx), "qout_obs": qo_s, "dVdt": A_dhdt, "P_lake": pl * A, "E_lake": ev * A, "R_obs": Robs, "R_hat": Rhat, "qout_reconstructed": Qrec})
    d.index.name = "date"; out.append(d.reset_index())
    ok = d.R_obs.notna() & d.R_hat.notna()
    if ok.sum() > 730:
        w = d[ok][["R_obs", "R_hat"]].resample("W").mean().dropna()
        nse = 1 - ((w.R_obs - w.R_hat) ** 2).sum() / ((w.R_obs - w.R_obs.mean()) ** 2).sum()
        skill.append(dict(lake=r.lake, weeks=len(w), R_obs_mean=w.R_obs.mean(), R_hat_mean=w.R_hat.mean(), bias_pct=100 * (w.R_hat.mean() / w.R_obs.mean() - 1), NSE_weekly=nse,
                          corr=w.corr().iloc[0, 1], E_mean=d.E_lake.mean(), P_mean=d.P_lake.mean()))
pd.concat(out).to_csv(ROOT / f"data/Level2/lake_balance_daily{SUF}.csv", index=False, float_format="%.3f")
sk = pd.DataFrame(skill); sk.round(2).to_csv(ROOT / f"data/Level2/lake_balance_skill{SUF}.csv", index=False)
print(sk.round(2).to_string(index=False))
fig, axs = plt.subplots(2, 4, figsize=(16, 7))
o = pd.concat(out)
for ax, lake in zip(axs.flat, sk.lake):
    d = o[o.lake == lake].set_index("date")[["R_obs", "R_hat"]].resample("W").mean()
    ax.plot(d.index, d.R_obs, lw=0.7, label="balance (observed)"); ax.plot(d.index, d.R_hat, lw=0.7, label="gauged + model"); ax.set_title(f"{lake} NSE {sk.set_index('lake').NSE_weekly[lake]:.2f}", fontsize=9)
axs.flat[0].legend(fontsize=7); fig.suptitle("River inflow to the lakes, weekly (m³/s): water balance vs gauged + regional model"); fig.tight_layout()
fig.savefig(ROOT / f"figures/lake_balance_skill{SUF}.png", dpi=120)
