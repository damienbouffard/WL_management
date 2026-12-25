"""Water-temperature model C (national version, wt_v2_experiments EXP['E15'], features available for every catchment) with and without the Vaud stations.
Same design as test 1 of vhv_retrain.py: the Vaud stations with temperature series (the "reliable" ones of vhv_stations_eval.py) are split into random folds of 2; base = model trained on
the BAFU stations only, aug = base + the other Vaud stations. Scored on 1999-2025 at the held-out Vaud stations (RMSE, bias, deg C).
Feature rows are built like src/national_wt_v3.py from the national forcing of the BAFU catchment. Output: data/Level2/q_v6/vhv_retrain_wt_2026-12-25.csv. Run from the project root."""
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
M = pd.read_csv(ROOT / "data/Level2/vhv_vaud/vhv_match_2026-12-25.csv"); M = M[M.flag.str.startswith("reliable")].copy()
M["err"] = np.abs(np.log(M.area_ratio)); M = M.sort_values("err").drop_duplicates("EZGNR")
stn = pd.read_csv(sorted((ROOT / "data/Level0/vhv_vaud").glob("stations_*.csv"))[-1]).set_index("code")
ids = pd.read_csv(N / "ids.csv"); dates = pd.DatetimeIndex(pd.read_csv(N / "dates.csv")["date"]); col = {e: i for i, e in enumerate(ids.EZGNR)}
rain, tabs, swe, melt, winp = (np.load(N / f"{k}.npy", mmap_mode="r") for k in ("rain", "tabs", "swe", "melt", "winp"))
ez = pd.read_csv(ROOT / "data/Level1/catchments/ezg_all_static.csv").set_index("EZGNR")
HP = pd.read_csv(ROOT / "data/Level1/catchments/hydropower_features.csv").set_index("EZGNR"); GL = pd.read_csv(ROOT / "data/Level1/catchments/glacier_features.csv").set_index("EZGNR")
sub = ids[ids.EZGNR.isin(M.EZGNR.astype(int))].reset_index(drop=True); links = W.lake_links(sub)
tw = pd.DataFrame({k: pd.read_csv(ROOT / f"data/Level0/simstrat/{v}_T1m_daily.csv", parse_dates=["date"], index_col="date")["T"] for k, v in W.KEYS.items() if (ROOT / f"data/Level0/simstrat/{v}_T1m_daily.csv").exists()}).reindex(dates)
lc = pd.read_csv(ROOT / "data/Level1/catchments/lake_catchments.csv").set_index("lake"); WW = {k: (lc.loc[k, "catchment_km2"] if k in lc.index else 11487.0) for k in tw.columns}
STAT = [c for c in feats if c in ez.columns and c != "rain_mean_annual_mm"]
rows = []
for r in M.itertuples():
    f0 = ROOT / "data/Level0/vhv_vaud" / f"{stn.id[r.code]}_{r.code}_T_daily.csv"
    if not f0.exists(): continue
    d0 = pd.read_csv(f0, sep=";", skiprows=1); v = pd.to_numeric(d0.iloc[:, -1], errors="coerce")
    t0 = pd.to_datetime(d0["ISO Date"], utc=True).dt.tz_convert("Europe/Zurich").dt.tz_localize(None).dt.normalize() - pd.Timedelta(days=1)
    wt = pd.Series(v.to_numpy(), index=t0).dropna()
    if len(wt) < 365: continue
    e = int(r.EZGNR); j = col[e]; area = float(ids.area_km2.iloc[j]); row = ez.loc[e]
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
    f["WT"] = wt.reindex(f.index); f["station"] = "VHV_" + r.code; f = f.reset_index(names="date")
    rows.append(f[["station", "date", "WT"] + list(dict.fromkeys(feats))]); print(r.code, int(f.WT.notna().sum()), flush=True)
new = pd.concat(rows); new = new[new.WT.notna() & new.Tmean90.notna() & (new.date <= "2025-12-31")]
old = E.X[E.X.WT.notna() & (E.X.date <= "2025-12-31")]; old = old[["station", "date", "WT"] + list(dict.fromkeys(feats))]
fit = lambda tr: lgb.LGBMRegressor(**p).fit(tr[feats], tr["WT"])
st = sorted(new.station.unique()); rng = np.random.default_rng(0); rng.shuffle(st); folds = [st[i::max(1, len(st) // 2)] for i in range(max(1, len(st) // 2))]
base = fit(old); out = []
for k, f in enumerate(folds):
    te = new[new.station.isin(f)].copy(); te["base"] = base.predict(te[feats]); te["aug"] = fit(pd.concat([old, new[~new.station.isin(f)]])).predict(te[feats]); out.append(te[["station", "date", "WT", "base", "aug"]]); print("fold", k, f, flush=True)
R = pd.concat(out); rm = lambda e: float(np.sqrt(np.mean(np.square(e))))
S = R.groupby("station").apply(lambda g: pd.Series(dict(n=len(g), rmse_base=rm(g.base - g.WT), rmse_aug=rm(g.aug - g.WT), bias_base=(g.base - g.WT).mean(), bias_aug=(g.aug - g.WT).mean(),
                                                         rmse_jja_base=rm((g.base - g.WT)[g.date.dt.month.isin([6, 7, 8])]), rmse_jja_aug=rm((g.aug - g.WT)[g.date.dt.month.isin([6, 7, 8])]))))
S.round(3).to_csv(ROOT / "data/Level2/q_v6/vhv_retrain_wt_2026-12-25.csv"); print(S.round(2).to_string()); print(S.median().round(3).to_string())
if "--final" in sys.argv:    # model C national with the Vaud stations, saved under NEW names
    m = fit(pd.concat([old, new])); m.booster_.save_model(str(ROOT / "data/Level2/models/river_temp_v3n_vhv.txt"))
    pd.Series(feats).to_csv(ROOT / "data/Level2/models/river_temp_v3n_vhv_features.csv", index=False, header=False); print("saved river_temp_v3n_vhv.txt")
