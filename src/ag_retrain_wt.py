"""Water-temperature model C (national version, EXP['E15']) with and without the Aargau-service stations (data/Level2/ag_hydrometrie).
Same design as src/vhv_retrain_wt.py but with 6 spatial blocks (KMeans on LV95 coordinates of the stations, seed 0) instead of random folds, because the AG stations are nested on a few rivers:
base = model trained on the BAFU stations only, aug = base + the AG stations of the other blocks. Scored on 1999-2025 at the held-out stations (RMSE, bias, bias for T > 18 deg C).
Feature rows are built like src/national_wt_v3.py. Output: data/Level2/q_v6/ag_retrain_wt_2026-12-26.csv. With --final: models/river_temp_v3n_ag.txt (BAFU + AG). Run from the project root."""
import sys, warnings
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wt_v2_experiments as E  # noqa: E402
import national_wt_v3 as W  # noqa: E402
from regional_features import all_features  # noqa: E402

warnings.filterwarnings("ignore")
ROOT, N = W.ROOT, W.N
feats, params, mono = E.EXP["E15"]; p = dict(params); p["monotone_constraints"] = [1 if c in E.MONO else 0 for c in feats]
M = pd.read_csv(ROOT / "data/Level2/ag_hydrometrie/ag_match_2026-12-26.csv"); M = M[M.flag.str.startswith("reliable")].copy()
M["err"] = np.abs(np.log(M.area_ratio)); M = M.sort_values("err").drop_duplicates("EZGNR")
D2 = ROOT / "data/Level2/ag_hydrometrie"; meta = pd.read_csv(ROOT / "data/Level0/ag_hydrometrie/stations_meta_2026-12-26.csv", sep=";").set_index("station_no")
ids = pd.read_csv(N / "ids.csv"); dates = pd.DatetimeIndex(pd.read_csv(N / "dates.csv")["date"]); col = {e: i for i, e in enumerate(ids.EZGNR)}
rain, tabs, swe, melt, winp = (np.load(N / f"{k}.npy", mmap_mode="r") for k in ("rain", "tabs", "swe", "melt", "winp"))
ez = pd.read_csv(ROOT / "data/Level1/catchments/ezg_all_static.csv").set_index("EZGNR")
HP = pd.read_csv(ROOT / "data/Level1/catchments/hydropower_features.csv").set_index("EZGNR"); GL = pd.read_csv(ROOT / "data/Level1/catchments/glacier_features.csv").set_index("EZGNR")
items = []   # (station label, EZGNR, daily temperature series)
for r in M.itertuples():
    f0 = next(iter(D2.glob(f"{r.station_no}_*_T_daily.csv")), None)
    if f0 is not None: items.append(("AG_" + r.station_no, int(r.EZGNR), pd.read_csv(f0, index_col=0, parse_dates=True).value.dropna()))
VH = "--with-vhv" in sys.argv
if VH:
    Mv = pd.read_csv(ROOT / "data/Level2/vhv_vaud/vhv_match_2026-12-25.csv"); Mv = Mv[Mv.flag.str.startswith("reliable")].copy()
    Mv["err"] = np.abs(np.log(Mv.area_ratio)); Mv = Mv.sort_values("err").drop_duplicates("EZGNR")
    stn = pd.read_csv(sorted((ROOT / "data/Level0/vhv_vaud").glob("stations_*.csv"))[-1]).set_index("code")
    for r in Mv.itertuples():
        fv = ROOT / "data/Level0/vhv_vaud" / f"{stn.id[r.code]}_{r.code}_T_daily.csv"
        if not fv.exists(): continue
        d0 = pd.read_csv(fv, sep=";", skiprows=1); v = pd.to_numeric(d0.iloc[:, -1], errors="coerce")
        t0 = pd.to_datetime(d0["ISO Date"], utc=True).dt.tz_convert("Europe/Zurich").dt.tz_localize(None).dt.normalize() - pd.Timedelta(days=1)
        items.append(("VHV_" + r.code, int(r.EZGNR), pd.Series(v.to_numpy(), index=t0).dropna()))
sub = ids[ids.EZGNR.isin([e for _, e, _ in items])].reset_index(drop=True); links = W.lake_links(sub)
tw = pd.DataFrame({k: pd.read_csv(ROOT / f"data/Level0/simstrat/{v}_T1m_daily.csv", parse_dates=["date"], index_col="date")["T"] for k, v in W.KEYS.items() if (ROOT / f"data/Level0/simstrat/{v}_T1m_daily.csv").exists()}).reindex(dates)
lc = pd.read_csv(ROOT / "data/Level1/catchments/lake_catchments.csv").set_index("lake"); WW = {k: (lc.loc[k, "catchment_km2"] if k in lc.index else 11487.0) for k in tw.columns}
STAT = [c for c in feats if c in ez.columns and c != "rain_mean_annual_mm"]
rows = []
for label, e, wt in items:
    if len(wt) < 365: continue
    j = col[e]; area = float(ids.area_km2.iloc[j]); row = ez.loc[e]
    pj = pd.Series(np.asarray(rain[:, j]), index=dates); tj = pd.Series(np.asarray(tabs[:, j]), index=dates)
    sn = pd.DataFrame({"swe_mm": np.asarray(swe[:, j]), "melt_mm": np.asarray(melt[:, j]), "water_input_mm": np.asarray(winp[:, j])}, index=dates)
    f = all_features(pj, tj, sn); f["Tmean14"] = tj.rolling(14, min_periods=14).mean(); f["rain_mean_annual_mm"] = pj.mean() * 365.25
    for c in STAT: f[c] = row[c]
    gs = GL.glac_frac.get(e, 0.0); zg = GL.glac_z_mean.get(e, np.nan); zg = row.mean_z if not (gs > 0 and np.isfinite(zg)) else zg
    f["gs"] = gs; f["gs_z"] = zg; f["gm7s"] = gs * np.maximum(f.Tmean7 - 0.0065 * (zg - row.mean_z), 0); f["gm30s"] = gs * np.maximum(f.Tmean30 - 0.0065 * (zg - row.mean_z), 0)
    f["hpn_q"] = HP.hp_qturb_m3s.get(e, 0.0) * 86.4 / area; f["hpn_qs"] = HP.hp_storage_qturb_m3s.get(e, 0.0) * 86.4 / area; f["hpn_res"] = HP.res_vol_Mm3.get(e, 0.0) * 1e3 / area
    keep, share, _ = links[e]; keep = [k for k in keep if k in tw.columns]
    if keep:
        w = np.array([WW[k] for k in keep]); w = w / w.sum(); tl = sum(a * tw[k] for a, k in zip(w, keep))
        f["lake_share"] = share; f["T_lake"] = tl; f["T_lake3"] = tl.rolling(3, min_periods=1).mean(); f["T_lake_anom"] = tl - f.Tmean30
    else:
        f["lake_share"] = 0.0; f["T_lake"] = f["T_lake3"] = f["T_lake_anom"] = np.nan
    for c in feats:
        if c not in f.columns: f[c] = np.nan
    f["WT"] = wt.reindex(f.index); f["station"] = label; f = f.reset_index(names="date")
    rows.append(f[["station", "date", "WT"] + list(dict.fromkeys(feats))]); print(label, int(f.WT.notna().sum()), flush=True)
allr = pd.concat(rows); allr = allr[allr.WT.notna() & allr.Tmean90.notna() & (allr.date <= "2025-12-31")]
new = allr[allr.station.str.startswith("AG_")]
old = E.X[E.X.WT.notna() & (E.X.date <= "2025-12-31")]; old = old[["station", "date", "WT"] + list(dict.fromkeys(feats))]
if VH: old = pd.concat([old, allr[allr.station.str.startswith("VHV_")]]); print("Vaud stations in base:", allr[allr.station.str.startswith("VHV_")].station.nunique(), flush=True)
fit = lambda tr: lgb.LGBMRegressor(**p).fit(tr[feats], tr["WT"])
from sklearn.cluster import KMeans
xy = np.array([[meta.E_LV95[t[3:]], meta.N_LV95[t[3:]]] for t in sorted(new.station.unique())]); names = sorted(new.station.unique())
blk = pd.Series(KMeans(6, n_init=10, random_state=0).fit_predict(xy), index=names); print(blk.groupby(blk).apply(list).to_dict(), flush=True)
base = fit(old); out = []
for k in sorted(blk.unique()):
    f = list(blk.index[blk == k]); te = new[new.station.isin(f)].copy(); te["base"] = base.predict(te[feats]); te["aug"] = fit(pd.concat([old, new[~new.station.isin(f)]])).predict(te[feats]); out.append(te[["station", "date", "WT", "base", "aug"]]); print("block", k, f, flush=True)
R = pd.concat(out); rm = lambda e: float(np.sqrt(np.mean(np.square(e))))
R["warm"] = R.WT > 18
S = R.groupby("station").apply(lambda g: pd.Series(dict(n=len(g), rmse_base=rm(g.base - g.WT), rmse_aug=rm(g.aug - g.WT), bias_base=(g.base - g.WT).mean(), bias_aug=(g.aug - g.WT).mean(),
                                                         rmse_jja_base=rm((g.base - g.WT)[g.date.dt.month.isin([6, 7, 8])]), rmse_jja_aug=rm((g.aug - g.WT)[g.date.dt.month.isin([6, 7, 8])]), bias_warm_base=(g.base - g.WT)[g.warm].mean(), bias_warm_aug=(g.aug - g.WT)[g.warm].mean())))
SUF = "_vhv" if VH else ""; S.round(3).to_csv(ROOT / f"data/Level2/q_v6/ag_retrain_wt{SUF}_2026-12-26.csv"); print(S.round(2).to_string()); print(S.median().round(3).to_string())
if "--final" in sys.argv:    # model C national with the AG stations, saved under NEW names
    nm = "river_temp_v3n_vhv_ag" if VH else "river_temp_v3n_ag"
    m = fit(pd.concat([old, new])); m.booster_.save_model(str(ROOT / f"data/Level2/models/{nm}.txt"))
    pd.Series(feats).to_csv(ROOT / f"data/Level2/models/{nm}_features.csv", index=False, header=False); print("saved", nm)
