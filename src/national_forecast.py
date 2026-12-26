"""National forecast: natural discharge of all 9129 catchments (regional model v5) for the next 5 days from the archived ICON-CH2-EPS run.

Weather per catchment: final RhiresD/TabsD (data/Level2/national, to 30 Nov 2026), then the preliminary daily grids (national_prelim.py), then the
ICON run reduced to every catchment (archive_icon.py, data/Level0/icon_ch2_eps/icon-ch2-eps-national_YYYYMMDDHH.npz). Daily conventions as in
forecast_chain.py (precipitation 06-06 UTC, temperature 00-24 UTC, first day completed with 0.75 of the preliminary value of the day before).
All 21 members are run (about 1 minute each); the output keeps the control and, per catchment and day, the 10th, 50th, 90th percentile and the maximum of the members. The snow and ice state is rebuilt from WINDOW_START with the same elevation-band physics as the model (regional_features_v4.physics).
Result: natural flow, no calibration (the calibrated and measurement-corrected values are in forecast_chain.py for the gauged stations).
Run from the project root: python src/national_forecast.py [YYYYMMDDHH]
Outputs: data/Level2/forecast/national_{run}.csv (catchment, date, scenario, q_m3s, area_km2) and national_{run}_check.csv (comparison at the gauged stations)
"""
import sys
import warnings
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from forecast_chain import icon_daily  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
N = ROOT / "data/Level2/national"; OUTD = ROOT / "data/Level2/forecast"
WINDOW_START = "2025-09-01"
_G = {}


def history():
    """Rain and temperature (days x catchments) from WINDOW_START to the last preliminary day, with the dates."""
    dates = pd.DatetimeIndex(pd.read_csv(N / "dates.csv")["date"]); rain, tabs = np.load(N / "rain.npy", mmap_mode="r"), np.load(N / "tabs.npy", mmap_mode="r")
    i0 = dates.get_loc(pd.Timestamp(WINDOW_START)); R, T, D = [np.asarray(rain[i0:], np.float32)], [np.asarray(tabs[i0:], np.float32)], [dates[i0:]]
    pd_ = pd.DatetimeIndex(pd.read_csv(N / "prelim_dates.csv")["date"]); pr, pt = np.load(N / "prelim_rain.npy"), np.load(N / "prelim_tabs.npy")
    keep = pd_ > dates[-1]; R.append(pr[keep]); T.append(pt[keep]); D.append(pd_[keep])
    return np.concatenate(R), np.concatenate(T), D[0].append(D[1])


def scenarios(run):
    z = np.load(ROOT / f"data/Level0/icon_ch2_eps/icon-ch2-eps-national_{run}.npz", allow_pickle=False)
    ids = pd.read_csv(N / "ids.csv"); assert list(z["catchments"].astype(str)) == [str(e) for e in ids.EZGNR]
    zz = {"steps": z["steps"], "stations": list(z["catchments"]), "tot_prec": z["tot_prec"], "t_2m": z["t_2m"], "run": z["run"]}
    P, T = icon_daily(zz, list(z["catchments"]), None)
    return P, T, [int(m) for m in z["members"]]


def build_series(P, T, m, R, Tt, dates):
    """History plus the ICON member m; returns rain, temperature arrays (days x catchments) and the dates."""
    day0 = min(P[m].index); prev = R[len(dates[dates < day0]) - 1]
    rp = P[m].copy(); rp.loc[day0] = rp.loc[day0] + 0.75 * prev
    nrow = len(dates[dates < day0]); fd = [d for d in rp.index if d >= day0 and d in T[m].index]
    r = np.concatenate([R[:nrow], rp.loc[fd].to_numpy(np.float32)]); t = np.concatenate([Tt[:nrow], T[m].loc[fd].to_numpy(np.float32)])
    return r, t, dates[dates < day0].append(pd.DatetimeIndex(fd)), day0


def snow_dd(T, P, ddf=3.0):
    """Degree-day snow of national_forcing.py (arrays days x catchments): swe, melt, water input."""
    swe = np.zeros(P.shape[1], np.float32); S = np.full(P.shape, np.nan, np.float32); M = S.copy(); W = S.copy()
    for i in range(len(T)):
        t, p = T[i], P[i]; bad = np.isnan(t) | np.isnan(p); fs = np.clip((2.0 - t) / 2.0, 0, 1); sw = swe + np.where(bad, 0, p * fs)
        melt = np.minimum(sw, ddf * np.maximum(np.nan_to_num(t), 0)); swe = np.where(bad, swe, sw - melt)
        S[i], M[i], W[i] = np.where(bad, np.nan, swe), np.where(bad, np.nan, melt), np.where(bad, np.nan, p * (1 - fs) + melt)
    return S, M, W


def init(path):
    import lightgbm as lgb
    from calendar_features import calendar_frame
    z = np.load(path, allow_pickle=True); _G.update({k: z[k] for k in ("rain", "tabs", "swe", "melt", "winp", "Wb", "psw", "mel", "ice", "pet")}); _G["dates"] = pd.DatetimeIndex(z["dates"])
    _G["ids"] = pd.read_csv(N / "ids.csv"); _G["ez"] = pd.read_csv(ROOT / "data/Level1/catchments/ezg_all_static.csv").set_index("EZGNR")
    _G["model"] = lgb.Booster(model_file=str(ROOT / "data/Level2/models/regional_v5_vhv_ag.txt")); _G["feats"] = pd.read_csv(ROOT / "data/Level2/models/regional_v5_vhv_ag_features.csv", header=None)[0].tolist()
    _G["HP"] = pd.read_csv(ROOT / "data/Level1/catchments/hydropower_features.csv").set_index("EZGNR"); _G["GL"] = pd.read_csv(ROOT / "data/Level1/catchments/glacier_features.csv").set_index("EZGNR")
    _G["CAL"] = calendar_frame(_G["dates"]); _G["STATIC"] = [c for c in _G["feats"] if c in _G["ez"].columns or c == "rain_mean_annual_mm"]


def predict_one(j):
    from regional_features import all_features
    from regional_features_v4 import feature_frame
    g = _G; dates = g["dates"]; feats = g["feats"]
    p = pd.Series(g["rain"][:, j], index=dates); t = pd.Series(g["tabs"][:, j], index=dates)
    sn = pd.DataFrame({"swe_mm": g["swe"][:, j], "melt_mm": g["melt"][:, j], "water_input_mm": g["winp"][:, j]}, index=dates)
    ph = {"Wb": g["Wb"][:, j], "swe": g["psw"][:, j], "melt": g["mel"][:, j], "ice": g["ice"][:, j], "pet": g["pet"][:, j]}
    f = all_features(p, t, sn).join(feature_frame(dates, p, t, ph)); f["P"] = f["P0"]
    e = g["ids"].EZGNR[j]; area = g["ids"].area_km2.iloc[j]; row = g["ez"].loc[e]
    for c in g["STATIC"]:
        f[c] = p.mean() * 365.25 if c == "rain_mean_annual_mm" else row[c]
    HP, GL = g["HP"], g["GL"]
    f["hpn_q"] = HP.hp_qturb_m3s.get(e, 0.0) * 86.4 / area; f["hpn_qs"] = HP.hp_storage_qturb_m3s.get(e, 0.0) * 86.4 / area; f["hpn_res"] = HP.res_vol_Mm3.get(e, 0.0) * 1e3 / area
    gs = GL.glac_frac.get(e, 0.0); zg = GL.glac_z_mean.get(e, np.nan); zg = row.mean_z if not (gs > 0 and np.isfinite(zg)) else zg
    f["gs"] = gs; f["gs_z"] = zg; f["gm7s"] = gs * np.maximum(f.Tmean7 - 0.0065 * (zg - row.mean_z), 0); f["gm30s"] = gs * np.maximum(f.Tmean30 - 0.0065 * (zg - row.mean_z), 0)
    CAL = g["CAL"]; f["sat"] = CAL.sat.to_numpy(); f["sunhol"] = CAL.sunhol.to_numpy(); f["bridge"] = CAL.bridge.to_numpy(); f["dow"] = dates.dayofweek.to_numpy()
    X = f[feats].to_numpy(np.float32); y = np.clip(g["model"].predict(X, num_threads=1), 0, None) ** 2
    y[np.isnan(X[:, feats.index("Psum90")]) | np.isnan(X[:, feats.index("bWsum60")])] = np.nan
    return (y * area / 86.4).astype(np.float32)


def run_scenario(rain, tabs, dates, tmp, procs):
    from regional_features_v4 import BANDS, physics
    ids = pd.read_csv(N / "ids.csv"); ez = pd.read_csv(ROOT / "data/Level1/catchments/ezg_all_static.csv").set_index("EZGNR").loc[ids.EZGNR]
    import geopandas as gpd
    gg = gpd.read_file(ROOT / "data/Level1/catchments/ezg_all.gpkg").set_index("EZGNR").loc[ids.EZGNR]; lat = 46.951 + (gg.geometry.centroid.y.to_numpy() - 1200000) / 111194.0
    ph = physics(tabs, rain, ez.mean_z.to_numpy(float), ez[BANDS].to_numpy(float), lat, dates.dayofyear.to_numpy()); swe, melt, winp = snow_dd(tabs, rain)
    np.savez(tmp, rain=rain, tabs=tabs, swe=swe, melt=melt, winp=winp, Wb=ph["Wb"], psw=ph["swe"], mel=ph["melt"], ice=ph["ice"], pet=ph["pet"], dates=dates.to_numpy())
    with get_context("spawn").Pool(procs, initializer=init, initargs=(str(tmp),)) as pool:
        cols = pool.map(predict_one, range(len(ids)), chunksize=32)
    return np.stack(cols, axis=1)


def main(run="2026122300", procs=4):
    OUTD.mkdir(parents=True, exist_ok=True); tmp = Path("/tmp") / f"national_window_{run}.npz"
    R, Tt, dates = history(); P, T, members = scenarios(run); day0 = min(P[0].index)
    ids = pd.read_csv(N / "ids.csv"); f0 = [d for d in P[0].index if d >= day0]
    print("members:", members, flush=True); qs = []
    for m in members:
        r, t, d, day0 = build_series(P, T, m, R, Tt, dates); q = run_scenario(r, t, d, tmp, procs); qs.append(q[d >= day0]); print("member", m, "done", flush=True)
    A = np.stack(qs); fd = d[d >= day0]   # members x days x catchments
    summ = {"ctrl": A[members.index(0)], "p10": np.nanpercentile(A, 10, axis=0), "p50": np.nanpercentile(A, 50, axis=0), "p90": np.nanpercentile(A, 90, axis=0), "max": np.nanmax(A, axis=0)}
    rows = [pd.DataFrame({"EZGNR": ids.EZGNR, "date": dd.date(), "scenario": nm, "q_m3s": v[i], "area_km2": ids.area_km2}) for nm, v in summ.items() for i, dd in enumerate(fd)]
    out = pd.concat(rows); out.to_csv(OUTD / f"national_{run}.csv", index=False, float_format="%.3f"); print("wrote", len(out), "rows")
    # check at the gauged stations: national natural flow against the station forecast of forecast_chain.py (control, raw model V8)
    sc = pd.read_csv(ROOT / "data/Level1/catchments/station_catchments.csv", dtype={"station": str}).set_index("station")
    fc = pd.read_csv(OUTD / f"forecast_{run}.csv", dtype={"station": str}); fc["date"] = pd.to_datetime(fc.date); c = out[out.scenario == "ctrl"].assign(date=lambda x: pd.to_datetime(x.date)).set_index(["EZGNR", "date"]).q_m3s
    chk = []
    for s, g in fc.groupby("station"):
        if s in sc.index and int(sc.loc[s, "EZGNR"]) in set(ids.EZGNR):
            e = int(sc.loc[s, "EZGNR"]); x = c.loc[e].reindex(g.date); chk.append(dict(station=s, ratio_to_station_model=float((x.to_numpy() / g.q_raw_ctrl.to_numpy()).mean())))
    ch = pd.DataFrame(chk); ch.to_csv(OUTD / f"national_{run}_check.csv", index=False, float_format="%.3f"); print("national / station-model (control, raw), median ratio %.2f, 10-90 %%: %.2f-%.2f" % (ch.ratio_to_station_model.median(), ch.ratio_to_station_model.quantile(0.1), ch.ratio_to_station_model.quantile(0.9)))


if __name__ == "__main__":
    main(*(sys.argv[1:2]))
