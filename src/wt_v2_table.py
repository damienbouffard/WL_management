"""Feature table for the river-temperature model v2 (BAFU stations, 1999-2026), cached in data/Level2/wt_v2/table.pkl.

Adds to v1 (air temperature, snow, discharge, altitude bands, lake share):
  glac_frac, hp_ratio, karst_perc            catchment descriptors (glacier-fed, hydropower-regulated, karst)
  lake_share, T_lake, T_lake3, T_lake_anom   Simstrat 1 m temperature of the outermost upstream lakes (area weighted) and its 3-day mean
  glac_melt7, glac_melt30                    glacier-melt proxy: glac_frac x positive air temperature at the glacier (2800 m, lapse 6.5 K/km)
  Re                                          extraterrestrial radiation (FAO-56) at the latitude of the station
Run from the project root: python src/wt_v2_table.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_simstrat import KEYS  # noqa: E402
from regional_features import all_features  # noqa: E402
from water_balance import read_station  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/Level2/wt_v2"; OUT.mkdir(exist_ok=True)
EXTRA_BASIN_KM2 = {"Bodensee Untersee": 11487.0}   # same constant as in station_lake_links.py
EXTRA = ["min_z", "max_z", "AS_Siedlungsflaechen", "AS_Landwirtschaftsflaechen", "AS_bestockteFlaechen", "AS_unproduktiveFlaechen", "rain_mean_annual_mm"]
BANDS = ["x_300", "x300_600", "x600_900", "x900_1200", "x1200_1500", "x1500_2000", "x2000_2500", "x2500_3000", "x3000_"]


def read_wt(no):
    f = ROOT / f"data/Level0/bafu/daily_wt/{no}_wt.csv"
    if not f.exists() or f.stat().st_size < 90:
        return None
    df = pd.read_csv(f, parse_dates=["timestamp_utc"]); df = df[df.parameter == "WT"]
    idx = df.timestamp_utc.dt.tz_convert("Europe/Zurich").dt.tz_localize(None).dt.floor("D")
    s = pd.Series(df.value.to_numpy(), index=idx)
    return s[~s.index.duplicated()].loc["1999":"2026"]


def re_fao(lat_deg, doy):
    phi = np.radians(lat_deg); dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    d = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39); ws = np.arccos(np.clip(-np.tan(phi) * np.tan(d), -1, 1))
    return 37.6 * dr * (ws * np.sin(phi) * np.sin(d) + np.cos(phi) * np.cos(d) * np.sin(ws))   # MJ m-2 d-1


if __name__ == "__main__":
    dom = pd.read_csv(ROOT / "data/Level1/station_domain.csv", dtype={"station": str})
    ez = pd.read_csv(ROOT / "data/Level1/catchments/ezg_all_static.csv")
    dom = dom.drop(columns=[c for c in ("CLC_Wasserflaechen",) if c in dom]).merge(ez[["EZGNR", "CLC_Wasserflaechen"]], on="EZGNR", how="left")
    st = dom[(dom.link_quality == "good") & dom.area_ok & (dom.area_km2 >= 5)].copy()
    ll = pd.read_csv(ROOT / "data/Level1/station_lakes.csv", dtype={"station": str}).set_index("station")
    lc = pd.read_csv(ROOT / "data/Level1/catchments/lake_catchments.csv").set_index("lake")
    tw = {}
    for lake, k in KEYS.items():
        f = ROOT / f"data/Level0/simstrat/{k}_T1m_daily.csv"
        if f.exists():
            tw[lake] = pd.read_csv(f, parse_dates=["date"], index_col="date")["T"]
    tw = pd.DataFrame(tw)
    rain = pd.read_csv(ROOT / "data/Level2/catchment_rain_daily.csv", index_col=0, parse_dates=True)
    T = pd.read_csv(ROOT / "data/Level2/catchment_tabs_daily.csv", index_col=0, parse_dates=True)
    SN = pd.read_csv(ROOT / "data/Level2/catchment_snow_daily.csv", dtype={"station": str}, parse_dates=["date"])
    SN = {k: g.set_index("date") for k, g in SN.groupby("station")}
    ids = pd.read_csv(ROOT / "data/Level2/national/ids.csv"); idates = pd.DatetimeIndex(pd.read_csv(ROOT / "data/Level2/national/dates.csv")["date"])
    colq = {int(e): i for i, e in enumerate(ids.EZGNR)}; QS = np.load(ROOT / "data/Level2/national/q_sim_v4.npy", mmap_mode="r")
    qcv = pd.read_csv(ROOT / "data/Level2/q_v4/cv_predictions.csv", dtype={"station": str}, parse_dates=["date"]); qcv = {k: g.set_index("date").pred for k, g in qcv.groupby("station")}
    HPF = pd.read_csv(ROOT / "data/Level1/catchments/hydropower_features.csv").set_index("EZGNR")
    GLF = pd.read_csv(ROOT / "data/Level1/catchments/glacier_features.csv").set_index("EZGNR")
    frames = []
    for r in st.itertuples():
        wt = read_wt(r.station)
        if wt is None or wt.loc[:"2025"].notna().sum() < 730:
            continue
        try:
            q = read_station(r.station, "Q")
        except FileNotFoundError:
            continue
        f = all_features(rain[r.station], T[r.station], SN[r.station])
        f["Q"] = q.reindex(f.index); f["q_mm"] = f.Q * 86.4 / r.area_km2
        for n in (30, 90):
            f[f"qrel{n}"] = f.q_mm / f.q_mm.rolling(n, min_periods=n // 2).mean()
        f["q_mm_roll7"] = f.q_mm.rolling(7, min_periods=4).mean()
        f["Tmean14"] = T[r.station].rolling(14, min_periods=14).mean()
        qs = qcv[r.station].reindex(f.index) if r.station in qcv else pd.Series(np.asarray(QS[:, colq[int(r.EZGNR)]]), index=idates).reindex(f.index) if int(r.EZGNR) in colq else pd.Series(np.nan, index=f.index)
        f["qs_mm"] = qs * 86.4 / r.area_km2; f["qs_roll7"] = f.qs_mm.rolling(7, min_periods=4).mean()
        for n in (30, 90):
            f[f"qsrel{n}"] = f.qs_mm / f.qs_mm.rolling(n, min_periods=n // 2).mean()
        gl_ = GLF.loc[int(r.EZGNR)] if int(r.EZGNR) in GLF.index else None
        gs = float(gl_.glac_frac) if gl_ is not None else 0.0; zg = float(gl_.glac_z_mean) if gl_ is not None and gl_.glac_frac > 0 else r.mean_z
        f["gs"] = gs; f["gs_z"] = zg; f["gm7s"] = gs * np.maximum(f.Tmean7 - 0.0065 * (zg - r.mean_z), 0); f["gm30s"] = gs * np.maximum(f.Tmean30 - 0.0065 * (zg - r.mean_z), 0)
        hp = HPF.loc[int(r.EZGNR)] if int(r.EZGNR) in HPF.index else None
        f["hpn_q"] = hp.hp_qturb_m3s * 86.4 / r.area_km2 if hp is not None else 0.0; f["hpn_qs"] = hp.hp_storage_qturb_m3s * 86.4 / r.area_km2 if hp is not None else 0.0
        f["hpn_res"] = hp.res_vol_Mm3 * 1e3 / r.area_km2 if hp is not None else 0.0
        f["WT"] = wt.reindex(f.index); f["station"] = r.station
        lakes = [k for k in str(ll.loc[r.station, "lakes"]).split(";") if k in tw.columns] if r.station in ll.index else []
        if lakes:
            w = np.array([lc.loc[k, "catchment_km2"] if k in lc.index else EXTRA_BASIN_KM2[k] for k in lakes]); w = w / w.sum()
            tl = sum(wi * tw[k] for wi, k in zip(w, lakes)).reindex(f.index)
            f["lake_share"] = ll.loc[r.station, "lake_basin_share"]; f["T_lake"] = tl; f["T_lake3"] = tl.rolling(3, min_periods=1).mean(); f["T_lake_anom"] = tl - f.Tmean30
        else:
            f["lake_share"] = 0.0; f["T_lake"] = np.nan; f["T_lake3"] = np.nan; f["T_lake_anom"] = np.nan
        tg = f.Tmean7 - 0.0065 * max(2800 - r.mean_z, 0)
        gl = (0 if pd.isna(r.glac_frac) else r.glac_frac)
        f["glac_melt7"] = gl * np.maximum(tg, 0); f["glac_melt30"] = gl * np.maximum(f.Tmean30 - 0.0065 * max(2800 - r.mean_z, 0), 0)
        gp = min(1.0, (r.x3000_ + 0.3 * r.x2500_3000) / 100.0)   # glacier proxy from the hypsometric bands (available for every catchment)
        f["glac_p"] = gp; f["gm7"] = gp * np.maximum(tg, 0); f["gm30"] = gp * np.maximum(f.Tmean30 - 0.0065 * max(2800 - r.mean_z, 0), 0)
        f["glac_frac"] = gl; f["hp_ratio"] = 0 if pd.isna(r.hp_ratio) else r.hp_ratio; f["karst_perc"] = 0 if pd.isna(r.karst_perc) else r.karst_perc
        f["res_ratio"] = 0.0 if pd.isna(getattr(r, "reservoir_cap", np.nan)) or not r.Q_mean > 0 else r.reservoir_cap * 1e3 / (r.Q_mean * 3.156e7)   # reservoir storage (10^3 m3 in the static table) over mean annual volume
        lat = 46.951 + (r.y - 1200000) / 111194.0; f["Re"] = re_fao(lat, f.index.dayofyear.to_numpy())
        for c in ["mean_z", "area_km2", "CLC_Wasserflaechen", "mean_s"] + EXTRA + BANDS + ["x", "y"]:
            f[c] = getattr(r, c)
        frames.append(f.reset_index(names="date"))
    X = pd.concat(frames)
    X = X[(X.WT.isna()) | ((X.WT > -0.5) & (X.WT < 32))]
    X = X.dropna(subset=["Tmean90"])
    X.to_pickle(OUT / "table.pkl")
    print(len(X), "rows;", X.station.nunique(), "stations; with WT:", X.WT.notna().sum())
