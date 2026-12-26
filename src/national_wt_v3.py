"""River temperature model v2n, applicable to EVERY BAFU catchment (nationally available descriptors only).

Features = wt_v2_experiments.EXP['E12'] (air temperature, snow, altitude bands, land cover, glacier proxy from the bands, temperature of the
outermost upstream lake). No discharge, hydropower or karst descriptors (they are not known for ungauged catchments).
Steps: (1) spatial block CV at the BAFU stations (8 blocks, seed 0, trained 1999-2025) -> data/Level2/wt_v2/cv_predictions_national_model_v3.csv, used to
validate the model that is applied to ungauged rivers; (2) final model on all stations -> models/river_temp_v3n.txt; (3) prediction for all catchments
over FROM..end of the forcing -> data/Level2/national/wt_v3n.npy (days x catchments, deg C) and wt_v3n_dates.csv.
Run from the project root: python src/national_wt_v3.py [--no-lakes]
"""
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import lightgbm as lgb
import numpy as np
import pandas as pd
from shapely import STRtree
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wt_v2_experiments as E  # noqa: E402
from download_simstrat import KEYS  # noqa: E402
from regional_features import all_features  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
N = ROOT / "data/Level2/national"; OUT = ROOT / "data/Level2/wt_v2"
FROM = "2024-10-01"          # first predicted day (90-day features need the preceding months of forcing, available from 1999)
feats, params, mono = E.EXP["E15"]
p = dict(params); p["monotone_constraints"] = [1 if c in E.MONO else 0 for c in feats]


def cv_and_final():
    d = E.X[E.X.WT.notna()].copy()
    st = d.drop_duplicates("station").set_index("station")[["x", "y"]]
    blk = pd.Series(KMeans(8, n_init=10, random_state=0).fit_predict(st), index=st.index); d["block"] = d.station.map(blk)
    ok = d.date <= "2025-12-31"; d["WT_cv"] = np.nan
    for b in sorted(d.block.unique()):
        tr, te = ok & (d.block != b), d.block == b
        d.loc[te, "WT_cv"] = lgb.LGBMRegressor(**p).fit(d.loc[tr, feats], d.loc[tr, "WT"]).predict(d.loc[te, feats]); print("block", b, flush=True)
    d[["station", "date", "WT", "WT_cv"]].to_csv(OUT / "cv_predictions_national_model_v3.csv", index=False, float_format="%.3f")
    m = lgb.LGBMRegressor(**p).fit(d.loc[ok, feats], d.loc[ok, "WT"])
    m.booster_.save_model(str(ROOT / "data/Level2/models/river_temp_v3n.txt")); pd.Series(feats).to_csv(ROOT / "data/Level2/models/river_temp_v3n_features.csv", index=False, header=False)
    return m


def lake_links(ids):
    """Outermost upstream lakes of every catchment (>= 90 % of the lake catchment inside), as in station_lake_links.py."""
    ez = gpd.read_file(ROOT / "data/Level1/catchments/ezg_all.gpkg").set_index("EZGNR")
    lc = pd.read_csv(ROOT / "data/Level1/catchments/lake_catchments.csv"); lkp = gpd.read_file(ROOT / "data/Level1/catchments/lakes.gpkg")
    lg = {r.lake: ez.geometry.loc[r.EZGNR].buffer(0) for r in lc.itertuples() if r.EZGNR in ez.index}
    area = {k: g.area for k, g in lg.items()}
    lg["Bodensee Untersee"] = lkp[lkp.Gewaessername == "Bodensee Untersee"].geometry.union_all().buffer(0); area["Bodensee Untersee"] = 11487e6
    names = list(lg); tree = STRtree([lg[k] for k in names]); out = {}
    for e in ids.EZGNR:
        g = ez.geometry.loc[e].buffer(0); ups = []
        for i in tree.query(g):
            k = names[i]
            if area[k] < g.area and lg[k].intersection(g).area / lg[k].area >= 0.9:
                ups.append(k)
        keep = [k for k in ups if not any(j != k and area[j] > area[k] and lg[k].intersection(lg[j]).area / lg[k].area >= 0.9 for j in ups)]
        out[e] = (keep, min(1.0, sum(area[k] for k in keep) / g.area), np.array([area[k] for k in keep]))
    return out


if __name__ == "__main__":
    nolakes = "--no-lakes" in sys.argv   # counterfactual of src/no_lakes.py: same model, lake descriptors removed, only lake-fed catchments
    vhv = "--vhv" in sys.argv    # model retrained with the Vaud stations (vhv_retrain_wt.py --final); output to wt_v4n.npy, existing files untouched
    ag = "--ag" in sys.argv      # model retrained with the Aargau-service stations (ag_retrain_wt.py --final, BAFU + AG); output to wt_v5n.npy, existing files untouched
    vag = "--vhv-ag" in sys.argv   # model with the Vaud and Aargau-service stations (ag_retrain_wt.py --with-vhv --final); output wt_v6n.npy
    model = lgb.Booster(model_file=str(ROOT / "data/Level2/models/river_temp_v3n_vhv_ag.txt")) if vag else lgb.Booster(model_file=str(ROOT / "data/Level2/models/river_temp_v3n_ag.txt")) if ag else lgb.Booster(model_file=str(ROOT / "data/Level2/models/river_temp_v3n_vhv.txt")) if vhv else lgb.Booster(model_file=str(ROOT / "data/Level2/models/river_temp_v3n.txt")) if nolakes else cv_and_final()
    ids = pd.read_csv(N / "ids.csv"); dates = pd.DatetimeIndex(pd.read_csv(N / "dates.csv")["date"]); sel = np.where(dates >= FROM)[0]
    rain, tabs, swe, melt, winp = (np.load(N / f"{k}.npy", mmap_mode="r") for k in ("rain", "tabs", "swe", "melt", "winp"))
    ez = pd.read_csv(ROOT / "data/Level1/catchments/ezg_all_static.csv").set_index("EZGNR")
    links = lake_links(ids)
    HP = pd.read_csv(ROOT / "data/Level1/catchments/hydropower_features.csv").set_index("EZGNR"); GL = pd.read_csv(ROOT / "data/Level1/catchments/glacier_features.csv").set_index("EZGNR")
    tw = pd.DataFrame({k: pd.read_csv(ROOT / f"data/Level0/simstrat/{v}_T1m_daily.csv", parse_dates=["date"], index_col="date")["T"] for k, v in KEYS.items() if (ROOT / f"data/Level0/simstrat/{v}_T1m_daily.csv").exists()}).reindex(dates)
    lc = pd.read_csv(ROOT / "data/Level1/catchments/lake_catchments.csv").set_index("lake")
    W = {k: (lc.loc[k, "catchment_km2"] if k in lc.index else 11487.0) for k in tw.columns}
    Q = np.full((len(sel), len(ids)), np.nan, np.float32)
    STAT = [c for c in feats if c in ez.columns and c != "rain_mean_annual_mm"]
    for j in range(len(ids)):
        if nolakes and not links[ids.EZGNR[j]][0]:
            continue
        pj = pd.Series(np.asarray(rain[:, j]), index=dates); tj = pd.Series(np.asarray(tabs[:, j]), index=dates)
        sn = pd.DataFrame({"swe_mm": np.asarray(swe[:, j]), "melt_mm": np.asarray(melt[:, j]), "water_input_mm": np.asarray(winp[:, j])}, index=dates)
        f = all_features(pj, tj, sn); row = ez.loc[ids.EZGNR[j]]
        f["Tmean14"] = tj.rolling(14, min_periods=14).mean(); f["rain_mean_annual_mm"] = pj.mean() * 365.25
        for c in STAT:
            f[c] = row[c]
        e_ = ids.EZGNR[j]; area = ids.area_km2.iloc[j]
        gs = GL.glac_frac.get(e_, 0.0); zg = GL.glac_z_mean.get(e_, np.nan); zg = row.mean_z if not (gs > 0 and np.isfinite(zg)) else zg
        f["gs"] = gs; f["gs_z"] = zg; f["gm7s"] = gs * np.maximum(f.Tmean7 - 0.0065 * (zg - row.mean_z), 0); f["gm30s"] = gs * np.maximum(f.Tmean30 - 0.0065 * (zg - row.mean_z), 0)
        f["hpn_q"] = HP.hp_qturb_m3s.get(e_, 0.0) * 86.4 / area; f["hpn_qs"] = HP.hp_storage_qturb_m3s.get(e_, 0.0) * 86.4 / area; f["hpn_res"] = HP.res_vol_Mm3.get(e_, 0.0) * 1e3 / area
        keep, share, w = links[ids.EZGNR[j]]; keep = [] if nolakes else [k for k in keep if k in tw.columns]
        if keep:
            ww = np.array([W[k] for k in keep]); ww = ww / ww.sum(); tl = sum(a * tw[k] for a, k in zip(ww, keep))
            f["lake_share"] = share; f["T_lake"] = tl; f["T_lake3"] = tl.rolling(3, min_periods=1).mean(); f["T_lake_anom"] = tl - f.Tmean30
        else:
            f["lake_share"] = 0.0; f["T_lake"] = f["T_lake3"] = f["T_lake_anom"] = np.nan
        X = f[feats].iloc[sel]; y = np.full(len(sel), np.nan, np.float32); ok = X.Tmean90.notna().to_numpy()
        y[ok] = model.predict(X[ok].to_numpy(np.float32), num_threads=4)
        Q[:, j] = y
        if j % 1000 == 0:
            print(j, "/", len(ids), flush=True)
    if nolakes:
        np.save(N / "wt_v3n_nolakes.npy", Q); sys.exit(0)
    if vag:
        np.save(N / "wt_v6n.npy", Q); sys.exit(0)
    if ag:
        np.save(N / "wt_v5n.npy", Q); sys.exit(0)
    if vhv:
        np.save(N / "wt_v4n.npy", Q); sys.exit(0)
    np.save(N / "wt_v3n.npy", Q); pd.DataFrame({"date": dates[sel]}).to_csv(N / "wt_v3n_dates.csv", index=False)
    print("done", Q.shape)
