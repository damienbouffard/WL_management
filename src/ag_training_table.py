"""Feature rows of the Aargau-service stations (data/Level2/ag_hydrometrie, src/download_ag.py) for the regional discharge model A, built exactly like
src/vhv_training_table.py (national forcing of the BAFU catchment, band snow/ice/PET physics, descriptors) plus the observed daily discharge.
Stations kept: flag "reliable" of src/ag_stations_eval.py (BAFU catchment area within 25 % of the catalogue area), one station per catchment (best area ratio).
Observed Q is rescaled to the BAFU catchment (Q * area_bafu / area_catalogue). Output: data/Level2/q_v4/table_ag.pkl. Run from the project root."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import national_predict_v5 as NP  # noqa: E402
from regional_features import all_features  # noqa: E402
from regional_features_v4 import feature_frame  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
D2 = ROOT / "data/Level2/ag_hydrometrie"
meta = pd.read_csv(ROOT / "data/Level0/ag_hydrometrie/stations_meta_2026-12-26.csv", sep=";").set_index("station_no")
M = pd.read_csv(D2 / "ag_match_2026-12-26.csv")
M = M[M.flag.str.startswith("reliable")].copy(); M["err"] = np.abs(np.log(M.area_ratio)); M = M.sort_values("err").drop_duplicates("EZGNR")
col = {e: i for i, e in enumerate(NP.ids.EZGNR)}
dates, ez = NP.dates, NP.ez
frames = []
for r in M.itertuples():
    qf = next(iter(D2.glob(f"{r.station_no}_*_Q_daily.csv")), None)
    if qf is None: continue
    j = col[int(r.EZGNR)]; e = int(r.EZGNR); area = float(NP.ids.area_km2.iloc[j]); row = ez.loc[e]
    p = pd.Series(np.asarray(NP.rain[:, j]), index=dates); t = pd.Series(np.asarray(NP.tabs[:, j]), index=dates)
    sn = pd.DataFrame({"swe_mm": np.asarray(NP.swe[:, j]), "melt_mm": np.asarray(NP.melt[:, j]), "water_input_mm": np.asarray(NP.winp[:, j])}, index=dates)
    f = all_features(p, t, sn).join(feature_frame(dates, p, t, {k: np.asarray(NP.phs[k][:, j]) for k in NP.PH})); f["P"] = f["P0"]
    for c in NP.STATIC: f[c] = p.mean() * 365.25 if c == "rain_mean_annual_mm" else row[c]
    for c in ["area_km2", "mean_z", "mean_s", "min_z", "max_z", "AS_Siedlungsflaechen", "AS_Landwirtschaftsflaechen", "AS_bestockteFlaechen", "AS_unproduktiveFlaechen"] + list(NP.BANDS if hasattr(NP, "BANDS") else []):
        f[c] = row[c] if c in row.index else np.nan
    f["area_km2"] = area
    f["hpn_q"] = NP.HP.hp_qturb_m3s.get(e, 0.0) * 86.4 / area; f["hpn_qs"] = NP.HP.hp_storage_qturb_m3s.get(e, 0.0) * 86.4 / area; f["hpn_res"] = NP.HP.res_vol_Mm3.get(e, 0.0) * 1e3 / area
    gs = NP.GL.glac_frac.get(e, 0.0); zg = NP.GL.glac_z_mean.get(e, np.nan); zg = row.mean_z if not (gs > 0 and np.isfinite(zg)) else zg
    f["gs"] = gs; f["gs_z"] = zg; f["gm7s"] = gs * np.maximum(f.Tmean7 - 0.0065 * (zg - row.mean_z), 0); f["gm30s"] = gs * np.maximum(f.Tmean30 - 0.0065 * (zg - row.mean_z), 0)
    f["sat"] = NP.CAL.sat.to_numpy(); f["sunhol"] = NP.CAL.sunhol.to_numpy(); f["bridge"] = NP.CAL.bridge.to_numpy(); f["dow"] = dates.dayofweek.to_numpy()
    q = pd.read_csv(qf, index_col=0, parse_dates=True).value.dropna() * (area / r.sheet_area_km2)
    f["Q"] = q.reindex(f.index); f["station"] = "AG_" + r.station_no; f["y"] = np.sqrt(f.Q * 86.4 / area)
    f["x"] = float(meta.E_LV95[r.station_no]); f["ycoord"] = float(meta.N_LV95[r.station_no])
    frames.append(f.reset_index(names="date")); print(r.station_no, e, round(area, 1), "Q days", int(f.Q.notna().sum()), flush=True)
X = pd.concat(frames).dropna(subset=["Psum90", "bWsum60", "petsum90"])
X.to_pickle(ROOT / "data/Level2/q_v4/table_ag.pkl"); print(len(X), X.station.nunique(), "stations; with Q:", int(X.Q.notna().sum()))
