"""Feature rows of the Vaud stations (data/Level0/vhv_vaud) for the regional discharge model A, built exactly like src/national_predict_v5.py
(national forcing of the BAFU catchment, band snow/ice/PET physics, descriptors), plus the observed discharge.
Stations kept: flag "reliable" of vhv_stations_eval.py (BAFU catchment area within 25 % of the station sheet), one station per catchment (best area ratio).
Observed Q is rescaled to the BAFU catchment (Q * area_bafu / area_sheet) so that the specific discharge is conserved.
Output: data/Level2/q_v4/table_vhv.pkl (same columns as table.pkl for the model features). Run from the project root."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import national_predict_v5 as NP  # noqa: E402  (loads national arrays and the model; main is guarded)
from regional_features import all_features  # noqa: E402
from regional_features_v4 import feature_frame  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
D0 = ROOT / "data/Level0/vhv_vaud"
M = pd.read_csv(ROOT / "data/Level2/vhv_vaud/vhv_match_2026-12-25.csv")
M = M[M.flag.str.startswith("reliable")].copy(); M["err"] = np.abs(np.log(M.area_ratio)); M = M.sort_values("err").drop_duplicates("EZGNR")
col = {e: i for i, e in enumerate(NP.ids.EZGNR)}
dates, ez = NP.dates, NP.ez


def read(f):
    d = pd.read_csv(f, sep=";", skiprows=1); v = pd.to_numeric(d.iloc[:, -1], errors="coerce")
    t = pd.to_datetime(d["ISO Date"], utc=True).dt.tz_convert("Europe/Zurich").dt.tz_localize(None).dt.normalize() - pd.Timedelta(days=1)
    return pd.Series(v.to_numpy(), index=t).dropna()


frames = []
for r in M.itertuples():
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
    q = read(D0 / f"{int(r.id) if hasattr(r, 'id') else 0}") if False else None
    st = pd.read_csv(sorted(D0.glob("stations_*.csv"))[-1]).set_index("code").loc[r.code]
    q = read(D0 / f"{st.id}_{r.code}_Q_daily.csv") * (area / r.sheet_area_km2)
    f["Q"] = q.reindex(f.index); f["station"] = "VHV_" + r.code; f["y"] = np.sqrt(f.Q * 86.4 / area)
    f["x"] = float(st.lon); f["ycoord"] = float(st.lat)    # placeholder, replaced below by LV95
    frames.append(f.reset_index(names="date")); print(r.code, e, round(area, 1), "Q days", int(f.Q.notna().sum()))
X = pd.concat(frames)
import geopandas as gpd
sc = gpd.GeoSeries(gpd.points_from_xy(X.x, X.ycoord), crs=4326).to_crs(2056); X["x"] = sc.x.to_numpy(); X["ycoord"] = sc.y.to_numpy()
X = X.dropna(subset=["Psum90", "bWsum60", "petsum90"])
X.to_pickle(ROOT / "data/Level2/q_v4/table_vhv.pkl"); print(len(X), X.station.nunique(), "stations; with Q:", int(X.Q.notna().sum()))
