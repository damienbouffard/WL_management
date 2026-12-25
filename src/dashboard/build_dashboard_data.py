"""Data of the map dashboard (JSON files in data/Level2/dashboard_v2/), for 173 gauged river stations and 18 lakes.

sites.json      one record per site: coordinates (LV95, km), thresholds (flood: BAFU alert levels 2-5 and return periods HQ2..HQ100; low: Q347 reference,
                NM7Q T2/T10; lakes: level thresholds and seasonal percentiles), model quality (cross-validation) and uncertainty class (1 good, 2 fair, 3 poor
                or not evaluated), upstream/downstream links, legal key.
status.json     per site, one character per day since 1999-01-01 (0 normal, 1-4 flood alert levels 2-5, a-c low-water classes) and the first date.
recent.json     last 150 days of daily values per site (Q, or level/outflow/inflow for lakes) and the climatological band (p10, p50, p90 by day of year).
weekly.json     weekly means of observation and model for the whole record (validation).
events.json     the 10 largest floods and the 10 most severe droughts of each site (declustered), with +-21 day daily windows of observation and model.
geo.json        Swiss border and lake outlines (LV95, km, simplified).
Run from the project root: python src/dashboard/build_dashboard_data.py
"""
import json
import re
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from water_balance import read_station

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent.parent
OUT = ROOT / "data/Level2/dashboard_v2"; OUT.mkdir(exist_ok=True)
START, END = pd.Timestamp("1999-01-01"), pd.Timestamp("2026-12-24")
DAYS = pd.date_range(START, END)
N = ROOT / "data/Level2/national"
RECENT = 150

props = {f["properties"]["key"]: f["properties"] for f in json.load(open(ROOT / "data/Level0/bafu/hydro_sensor_pq.geojson"))["features"]}
dom = pd.read_csv(ROOT / "data/Level1/station_domain.csv", dtype={"station": str}).set_index("station")
rp = pd.read_csv(ROOT / "data/Level1/return_periods.csv", dtype={"station": str})
# discharge: regional model v4 (spatial CV 1999-2025 = honest regional scores) and its local calibration (strict holdout 2024-2026)
sc = pd.read_csv(ROOT / "data/Level2/q_v5/scores.csv", dtype={"station": str}).set_index("station")
sc = sc.rename(columns={"nse": "NSE", "nse_log": "NSE_log", "kge": "KGE", "vol_bias": "volume_bias_pct"})
QV4 = pd.read_csv(ROOT / "data/Level2/q_v5/cv_predictions.csv", dtype={"station": str}, parse_dates=["date"])
QV4 = {k: g.set_index("date") for k, g in QV4.groupby("station")}
# December 2026: the spatial-CV predictions end on 30 Nov (final gridded weather); the production model driven by the preliminary grids (forecast_chain.py) continues the curve
NS = pd.read_csv(sorted((ROOT / "data/Level2/forecast").glob("nowcast_series_*.csv"))[-1], dtype={"station": str}, parse_dates=["date"]); NS = {k: g.set_index("date") for k, g in NS.groupby("station")}
CUT = "2026-12-01"   # first day of the production-model extension (marked in the page)
# hybrid model (physics + learned parameters), held-out stations of the four spatial blocks, to 30 Nov 2026 (src/hybrid_basins.py)
HYB = {}
for b in range(4):
    hd = pd.read_csv(ROOT / f"data/Level2/hybrid/natb{b}_gd_hr_lq_go_discharge.csv", parse_dates=["date"], index_col="date")
    for c in [c for c in hd.columns if not c.endswith("_lgb")]:
        HYB[str(c)] = hd[c]
# temperature: model v2 (spatial CV) and its local calibration
wsc = pd.read_csv(ROOT / "data/Level2/wt_v3/scores.csv", dtype={"station": str}).set_index("station")
reg = pd.read_csv(ROOT / "data/Level1/lake_regulation_table.csv").set_index("lake")
bal = pd.read_csv(ROOT / "data/Level2/lake_balance_daily.csv", parse_dates=["date"])
skill = pd.read_csv(ROOT / "data/Level2/lake_balance_skill.csv").set_index("lake")
lcat = pd.read_csv(ROOT / "data/Level1/catchments/lake_catchments.csv", dtype={"stations": str}).set_index("lake")
stor = pd.read_csv(ROOT / "data/Level2/river_storage_by_station_year.csv", dtype={"station": str})
Q347 = stor.groupby("station").Q347_ref.first()
ids = pd.read_csv(N / "ids.csv"); dates = pd.DatetimeIndex(pd.read_csv(N / "dates.csv")["date"])
WTN = np.load(N / "wt_v3n.npy", mmap_mode="r"); WTN_dates = pd.DatetimeIndex(pd.read_csv(N / "wt_v3n_dates.csv")["date"]); WTN_col = {int(e): i for i, e in enumerate(ids.EZGNR)}   # national temperature model v2n


def num(v):
    m = re.match(r"\s*([\d.]+)", str(v or ""))
    return float(m.group(1)) if m else np.nan


def r(x, k=2):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), k)


def declust(s, n, k, gap, largest=True):
    """The k most extreme local events of a series, at least `gap` days apart."""
    s = s.dropna(); out = []
    order = s.sort_values(ascending=not largest)
    for t, v in order.items():
        if all(abs((t - u).days) >= gap for u, _ in out):
            out.append((t, v))
        if len(out) == k:
            break
    return sorted(out)


def window(s, t, h=21):
    w = s.reindex(pd.date_range(t - pd.Timedelta(days=h), t + pd.Timedelta(days=h)))
    return [r(x, 2) for x in w.values]


def classes(s, flood_thr, low_thr):
    """Daily class string. flood_thr: 4 thresholds (alert levels 2-5); low_thr: 3 thresholds (a, b, c) applied to the 7-day mean."""
    s = s.reindex(DAYS); low = s.rolling(7, min_periods=4).mean()
    c = np.array(["0"] * len(s), dtype="<U1")
    for i, t in enumerate(low_thr):
        if t is not None and not np.isnan(t): c[(low < t).to_numpy()] = "abc"[i]
    for i, t in enumerate(flood_thr):
        if t is not None and not np.isnan(t): c[(s >= t).to_numpy()] = "1234"[i]
    c[s.isna().to_numpy()] = "n"
    return "".join(c)


sites, status, recent, weekly, events = [], {}, {}, {}, {}
RQ, LS, WTS, wtstatus, wtval, MODS = {}, {}, {}, {}, {}, {}   # river discharge, lake series, water temperature series
clim_doy = lambda s: s.groupby(s.index.dayofyear).quantile([0.1, 0.5, 0.9]).unstack()
cvp = pd.read_csv(ROOT / "data/Level2/wt_v3/cv_predictions.csv", dtype={"station": str}, parse_dates=["date"])


def read_wt(no):
    f = ROOT / f"data/Level0/bafu/daily_wt/{no}_wt.csv"
    if not f.exists() or f.stat().st_size < 90:
        return None
    df = pd.read_csv(f, parse_dates=["timestamp_utc"]); df = df[df.parameter == "WT"]
    idx = df.timestamp_utc.dt.tz_convert("Europe/Zurich").dt.tz_localize(None).dt.floor("D")
    x = pd.Series(df.value.to_numpy(), index=idx); x = x[~x.index.duplicated()]
    x = x[(x > -0.5) & (x < 32)]
    return x.reindex(DAYS)


# ---------- rivers
for no, d in dom.iterrows():
    try:
        q = read_station(no, "Q").loc["1999":"2026"]
    except FileNotFoundError:
        continue
    q = q[q >= 0].reindex(DAYS)
    if q.notna().sum() < 3 * 365:
        continue
    p = props.get(no, {})
    fl = [num(p.get(f"wl_{i}")) for i in range(1, 5)]
    R = rp[rp.station == no]
    hq = {int(t): (r(a), r(b), r(c)) for t, a, b, c in R[R.kind == "hq"][["T", "q", "q_lo", "q_hi"]].itertuples(index=False)}
    nq = {int(t): (r(a), r(b), r(c)) for t, a, b, c in R[R.kind == "nq"][["T", "q", "q_lo", "q_hi"]].itertuples(index=False)}
    full = q.groupby(q.index.year).count() > 330
    ann_min7 = q.rolling(7, min_periods=5).mean().groupby(q.index.year).min()[full]
    ann_max = q.groupby(q.index.year).max()[full]
    emp2, emp10 = float(ann_min7.median()), float(ann_min7.quantile(0.1))
    # the PDF parser can pick wrong numbers on some layouts: keep an official value only if it is close to the empirical one of the 1999-2026 record
    ok_nq = 2 in nq and 10 in nq and 0.5 <= nq[2][0] / max(emp2, 1e-9) <= 2.0 and 0.4 <= nq[10][0] / max(emp10, 1e-9) <= 2.5 and nq[10][0] <= nq[2][0]
    if not ok_nq:
        nq = {}
    ok_hq = 2 in hq and 10 in hq and 0.4 <= hq[2][0] / max(float(ann_max.median()), 1e-9) <= 2.5 and hq[10][0] >= hq[2][0]
    if not ok_hq:
        hq = {}
    nq2 = nq[2][0] if ok_nq else emp2; nq10 = nq[10][0] if ok_nq else emp10
    q347 = float(Q347.get(no, np.nan))
    if all(np.isnan(fl)) and hq:
        fl = [hq.get(2, (np.nan,))[0], hq.get(10, (np.nan,))[0], hq.get(30, (np.nan,))[0], hq.get(100, (np.nan,))[0]]
    lowthr = [q347, min(q347, nq2), min(q347, nq2, nq10)]   # classes a > b > c by construction
    status[no] = classes(q, fl, lowthr); RQ[no] = q
    wt = read_wt(no)
    has_wt = wt is not None and wt.notna().sum() > 730
    if has_wt:
        WTS[no] = wt; wtstatus[no] = "".join('n' if np.isnan(v) else chr(65 + int(min(30, max(0, round(v))))) for v in wt.values)
    in_dom = bool(d.dom_C) if "dom_C" in d else False
    mod = QV4[no].pred.reindex(DAYS) if (no in QV4 and in_dom) else None   # held-out-station prediction, not the in-sample national run
    cal = QV4[no].cal.reindex(DAYS) if (no in QV4 and in_dom) else None
    if mod is not None and no in NS:   # from 1 Dec: production model with the preliminary grids (not held out)
        mod = mod.combine_first(NS[no].q_raw.reindex(DAYS)[CUT:]); cal = cal.combine_first(NS[no].q_cal.reindex(DAYS)[CUT:])
    hyb = HYB[no].reindex(DAYS) if no in HYB else None
    MODS[no] = mod
    # quality and uncertainty class
    if no in sc.index:
        nse, nsel, vb, kge = float(sc.loc[no, "NSE"]), float(sc.loc[no, "NSE_log"]), float(sc.loc[no, "volume_bias_pct"]), float(sc.loc[no, "KGE"])
        unc = 1 if (nse > 0.75 and abs(vb) < 10) else (2 if nse > 0.5 else 3)
    else:
        nse = nsel = vb = kge = None; unc = 3
    sites.append(dict(id=no, kind="river", name=d.label, river=d.river, x=r(d.x / 1000, 2), y=r(d.y / 1000, 2), area=r(d.area_km2, 1), alt=r(d.mean_z, 0), glac=r(d.get("glac_frac"), 3),
                      hp=r(d.get("hp_qturb"), 2), unit="m³/s", thr_flood=[r(x) for x in fl], thr_low=[r(x) for x in lowthr], hq=hq, nq=nq, thr_source=dict(hq="official" if ok_hq else "none", nq="official" if ok_nq else "empirical"), q_mean=r(q.mean(), 2),
                      nse=r(nse), nse_log=r(nsel), vol_bias=r(vb, 1), kge=r(kge), model_valid=bool(mod is not None), unc=unc, wt_rmse=r(wsc.RMSE.get(no)) if no in wsc.index else None, wt_rmse_cal=r(wsc.RMSE_cal_holdout.get(no)) if no in wsc.index else None, wt_rmse_hold=r(wsc.RMSE_regional_holdout.get(no)) if no in wsc.index else None,
                      nse_cal=r(sc.nse_cal_holdout.get(no)) if no in sc.index else None, nse_log_cal=r(sc.nse_log_cal_holdout.get(no)) if no in sc.index else None, nse_hold=r(sc.nse_reg_holdout.get(no)) if no in sc.index else None,
                      vol_bias_cal=r(sc.vol_bias_cal_holdout.get(no), 1) if no in sc.index else None, has_wt=bool(has_wt)))
    t_end = q.index[-1]
    rec = q.iloc[-RECENT:]
    cl = clim_doy(q.loc[:"2025"].dropna())
    recent[no] = dict(q=[r(x, 2) for x in rec.values], p10=[r(cl.loc[min(366, i), 0.1], 2) for i in rec.index.dayofyear], p50=[r(cl.loc[min(366, i), 0.5], 2) for i in rec.index.dayofyear],
                      p90=[r(cl.loc[min(366, i), 0.9], 2) for i in rec.index.dayofyear], mod=[r(x, 2) for x in mod.reindex(rec.index).values] if mod is not None else None,
                      cal=[r(x, 2) for x in cal.reindex(rec.index).values] if cal is not None else None,
                      hyb=[r(x, 2) for x in hyb.reindex(rec.index).values] if hyb is not None else None, op_from=CUT)
    w = pd.DataFrame({"obs": q, "mod": mod if mod is not None else np.nan, "cal": cal if cal is not None else np.nan}).resample("W").mean()
    qq = None
    if mod is not None:
        PQ = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999]
        dd = pd.DataFrame({"o": q, "m": mod, "c": cal}).dropna(subset=["o", "m"])
        if len(dd) > 1000:
            qq = dict(p=PQ, o=[r(x, 3) for x in dd.o.quantile(PQ)], m=[r(x, 3) for x in dd.m.quantile(PQ)], c=[r(x, 3) for x in dd.c.dropna().quantile(PQ)] if dd.c.notna().sum() > 1000 else None)
    weekly[no] = dict(qq=qq, t0=str(w.index[0].date()), obs=[r(x, 1) for x in w.obs.values], mod=[r(x, 1) for x in w["mod"].values], cal=[r(x, 1) for x in w["cal"].values] if cal is not None else None)
    ez_ = int(d.EZGNR) if "EZGNR" in d and not pd.isna(d.EZGNR) else None
    ez_ = {"2117": 175931}.get(no, ez_)   # station 2117 is linked to a 1.4 km2 tributary in station_static.csv; the Drance de Bagnes catchment is 175931 (254.0 km2, official 253.7)
    if not has_wt and ez_ in WTN_col:
        tn = pd.Series(np.asarray(WTN[:, WTN_col[ez_]], dtype=float), index=WTN_dates).reindex(rec.index)
        recent[no]["wt"] = [None] * len(rec); recent[no]["wt_mod"] = [r(x, 1) for x in tn.values]; sites[-1]["has_wtm"] = True
    if has_wt:
        recent[no]["wt"] = [r(x, 1) for x in wt.iloc[-RECENT:].values]
        c = cvp[cvp.station == no].set_index("date")
        recent[no]["wt_mod"] = [r(x, 1) for x in c.WT_cv.reindex(wt.iloc[-RECENT:].index).values]; recent[no]["wt_cal"] = [r(x, 1) for x in c.WT_cal.reindex(wt.iloc[-RECENT:].index).values]
        wk = pd.DataFrame({"o": wt, "m": c.WT_cv.reindex(DAYS), "c": c.WT_cal.reindex(DAYS)}).resample("W").mean()
        weekly[no]["wt_obs"] = [r(x, 1) for x in wk.o.values]; weekly[no]["wt_mod"] = [r(x, 1) for x in wk.m.values]; weekly[no]["wt_cal"] = [r(x, 1) for x in wk.c.values]
        cc = c.dropna(subset=["WT", "WT_cv"]); e = cc.WT_cv - cc.WT
        samp = cc.sample(min(700, len(cc)), random_state=0)
        mo = e.groupby(e.index.month)
        hot = e[(e.index.year.isin([2003, 2018, 2022])) & e.index.month.isin([7, 8])]
        wtval[no] = dict(pairs=[[r(a, 1), r(b, 1)] for a, b in zip(samp.WT, samp.WT_cv)], rmse_month=[r(np.sqrt((mo.get_group(m) ** 2).mean()), 2) if m in mo.groups else None for m in range(1, 13)],
                         bias_month=[r(mo.get_group(m).mean(), 2) if m in mo.groups else None for m in range(1, 13)], n=int(len(cc)), rmse=r(np.sqrt((e ** 2).mean()), 2), bias=r(e.mean(), 2),
                         nse=r(1 - (e ** 2).sum() / ((cc.WT - cc.WT.mean()) ** 2).sum(), 2), rmse_hot=r(np.sqrt((hot ** 2).mean()), 2) if len(hot) else None, n_hot=int(len(hot)),
                         rmse_hi=r(np.sqrt((e[cc.WT > 18] ** 2).mean()), 2) if (cc.WT > 18).sum() > 50 else None, bias_hi=r(e[cc.WT > 18].mean(), 2) if (cc.WT > 18).sum() > 50 else None)
    ev = {"flood": [], "drought": []}
    for t, v in declust(q, 10, 10, 20, True):
        ev["flood"].append(dict(date=str(t.date()), value=r(v), obs=window(q, t), mod=window(mod, t) if mod is not None else None,
                                T_est=None if not hq else float(np.interp(v, [hq[k][0] for k in sorted(hq)], sorted(hq)) if v >= hq[min(hq)][0] else 1.0)))
    q7 = q.rolling(7, min_periods=5).mean()
    for t, v in declust(q7, 10, 10, 45, False):
        ev["drought"].append(dict(date=str(t.date()), value=r(v), obs=window(q, t, 30), mod=window(mod, t, 30) if mod is not None else None))
    events[no] = ev

# ---------- lakes
for lake, g in bal.groupby("lake"):
    g = g.set_index("date").reindex(DAYS)
    lv = g.level_m
    if lv.notna().sum() < 3 * 365 or lake == "Lago Maggiore" and lv.notna().sum() < 3 * 365:
        continue
    fl = [reg.loc[lake, f"danger{i}_m"] if lake in reg.index else np.nan for i in (2, 3, 4, 5)]
    if all(np.isnan(fl)):
        fl = [np.nan] * 4
    doy = lv.loc[:"2025"].groupby(lv.loc[:"2025"].index.dayofyear)
    p5 = doy.quantile(0.05).rolling(15, center=True, min_periods=1).mean(); p1 = doy.quantile(0.01).rolling(15, center=True, min_periods=1).mean(); pmin = doy.min()
    lowthr_series = pd.Series(lv.index.dayofyear.map(lambda i: p5.get(min(i, 366))), index=lv.index)
    s = lv.rolling(7, min_periods=4).mean()
    c = np.array(["0"] * len(lv), dtype="<U1")
    for k, th in enumerate((p5, p1, pmin)):
        tt = pd.Series(lv.index.dayofyear.map(lambda i: th.get(min(i, 366))), index=lv.index)
        c[(s < tt).to_numpy()] = "abc"[k]
    for i, t in enumerate(fl):
        if not np.isnan(t): c[(lv >= t).to_numpy()] = "1234"[i]
    c[lv.isna().to_numpy()] = "n"
    sid = "L_" + re.sub(r"\W+", "", lake)
    Efill = g.E_lake.fillna(g.E_lake.groupby(g.index.dayofyear).transform("mean"))
    netmod = g.R_hat + g.P_lake - Efill          # modelled net inflow (gauged + regional model + rain - evaporation), m3/s
    status[sid] = "".join(c)
    rec_out = g.qout_reconstructed.rolling(7, center=True, min_periods=3).mean() if g.qout_obs.notna().sum() < 365 and g.qout_reconstructed.notna().sum() > 3 * 365 else None   # smoothed outflow reconstructed from the balance
    LS[sid] = dict(level=lv, out=g.qout_obs, net=g.dVdt + g.qout_obs, netmod=netmod, out_rec=rec_out)
    cen = None
    sk = skill.loc[lake] if lake in skill.index else None
    unc = 3 if sk is None else (1 if (sk.NSE_weekly > 0.85 and abs(sk.bias_pct) < 6) else (2 if sk.NSE_weekly > 0.65 and abs(sk.bias_pct) < 15 else 3))
    st = [x for x in str(lcat.loc[lake, "stations"]).split(";") if x and x != "nan"] if lake in lcat.index else []
    sites.append(dict(id=sid, kind="lake", name=lake, area=r(lcat.loc[lake, "lake_km2"], 1) if lake in lcat.index else None, unit="m s.m.", thr_flood=[r(x, 2) for x in fl],
                      thr_low=[None, None, None], q_realistic_max=r(reg.loc[lake, "q_realistic_max_m3s"], 0) if lake in reg.index else None,
                      q_outflow_alert=[r(reg.loc[lake, f"outflow_danger{i}_m3s"], 0) for i in (2, 3, 4, 5)] if lake in reg.index else None,
                      downstream_lake=(reg.loc[lake, "downstream"] if lake in reg.index else None), up_stations=st,
                      nse=r(sk.NSE_weekly) if sk is not None else None, vol_bias=r(sk.bias_pct, 1) if sk is not None else None, model_valid=sk is not None, unc=unc,
                      has_outflow=bool(g.qout_obs.notna().sum() > 365)))
    rec = g.iloc[-RECENT:]
    cl = clim_doy(lv.loc[:"2025"].dropna())
    recent[sid] = dict(level=[r(x, 3) for x in rec.level_m.values], q=[r(x, 1) for x in rec.qout_obs.values], net=[r(x, 1) for x in (rec.dVdt + rec.qout_obs).values],
                       p10=[r(cl.loc[min(366, i), 0.1], 3) for i in rec.index.dayofyear], p50=[r(cl.loc[min(366, i), 0.5], 3) for i in rec.index.dayofyear], p90=[r(cl.loc[min(366, i), 0.9], 3) for i in rec.index.dayofyear])
    # modelled level over the recent window: observed level at the start + cumulated (modelled net inflow - outflow), constant lake area
    A_m2 = float(lcat.loc[lake, "lake_km2"]) * 1e6 if lake in lcat.index else np.nan
    qo = g.qout_obs.fillna(rec_out) if rec_out is not None else g.qout_obs
    dv = ((netmod - qo) * 86400 / A_m2).iloc[-RECENT:]
    lm = rec.level_m.iloc[0] + dv.fillna(0).cumsum(); lm[dv.isna()] = np.nan
    recent[sid]["mod"] = [r(x, 3) for x in lm.values] if np.isfinite(A_m2) else None
    w = pd.DataFrame({"level": lv, "out": g.qout_obs, "Robs": g.R_obs, "Rhat": g.R_hat}).resample("W").mean()
    weekly[sid] = dict(t0=str(w.index[0].date()), **{k: [r(x, 3 if k == "level" else 1) for x in w[k].values] for k in w})
    ev = {"flood": [], "drought": []}
    for t, v in declust(lv, 10, 10, 20, True):
        ev["flood"].append(dict(date=str(t.date()), value=r(v, 3), obs=window(lv, t), out=window(g.qout_obs, t), net=window(g.dVdt + g.qout_obs, t), R_hat=window(g.R_hat, t), netmod=window(netmod, t)))
    for t, v in declust(lv - pd.Series(lv.index.dayofyear.map(lambda i: p5.get(min(i, 366))), index=lv.index) * 0 - lv.groupby(lv.index.dayofyear).transform("median"), 10, 10, 60, False):
        ev["drought"].append(dict(date=str(t.date()), value=r(lv.get(t), 3), anomaly_m=r(v, 3), obs=window(lv, t, 30), out=window(g.qout_obs, t, 30), net=window(g.dVdt + g.qout_obs, t, 30), netmod=window(netmod, t, 30)))
    events[sid] = ev

# ---------- links (upstream / downstream)
sc_poly = gpd.read_file(ROOT / "data/Level1/catchments/station_catchments.gpkg")
sc_poly["station"] = sc_poly.station.astype(str); sc_poly = sc_poly.set_index("station")
ok = {s["id"] for s in sites if s["kind"] == "river"}
down = {}
geom = {k: sc_poly.geometry[k].buffer(0) for k in ok if k in sc_poly.index}
for a in geom:
    best, ba = None, 1e18
    for b in geom:
        if a == b: continue
        A, B = geom[a], geom[b]
        if B.area > A.area * 1.05 and A.intersection(B).area > 0.95 * A.area and B.area < ba:
            best, ba = b, B.area
    down[a] = best
up = {}
for a, b in down.items():
    if b: up.setdefault(b, []).append(a)
byid = {s["id"]: s for s in sites}
for s in sites:
    if s["kind"] == "river":
        s["down"] = down.get(s["id"]); s["up"] = up.get(s["id"], [])
for s in sites:
    if s["kind"] == "lake":
        s["up"] = [u for u in s["up_stations"] if u in ok]; s.pop("up_stations")
        dl = s.get("downstream_lake")
        s["down"] = ("L_" + re.sub(r"\W+", "", str(dl).split(":")[0])) if isinstance(dl, str) and dl else None
        if s["down"] and s["down"] not in byid: s["down"] = None

# ---------- levers: outflow station and downstream chain of each lake, windows of linked sites on the same dates
OUTST = {"Léman": 2606, "Bielersee": 2029, "Thunersee": 2030, "Brienzersee": 2457, "Vierwaldstättersee": 2152, "Zugersee": 2125, "Zürichsee": 2099, "Walensee": 2104, "Lago di Lugano": 2167, "Sarnersee": 2102}
# lake -> next lake fed by its outflow, with travel time in days (Linth canal, Sarneraa, Tresa, Zihl canal, Broye, Lorze)
LAKE_DOWN = {"L_Walensee": ("L_Zürichsee", 1), "L_Sarnersee": ("L_Vierwaldstättersee", 1), "L_LagodiLugano": ("L_LagoMaggiore", 2), "L_Ägerisee": ("L_Zugersee", 1), "L_Murtensee": ("L_LacdeNeuchâtel", 1), "L_LacdeNeuchâtel": ("L_Bielersee", 1), "L_Baldeggersee": ("L_Hallwilersee", 1)}
ctl = {}          # river station -> [{lake, lag}] lakes whose outflow reaches it
for sx in sites:
    if sx["kind"] != "lake":
        continue
    o = str(OUTST.get(sx["name"], ""))
    sx["out_site"] = o if o in ok else None
    dl = sx.get("downstream_lake"); lag = 0
    if isinstance(dl, str) and ":" in dl:
        try: lag = int(float(dl.split(":")[1]))
        except ValueError: lag = 0
    sx["down_lag"] = lag
    if sx["id"] in LAKE_DOWN and not sx.get("down"):      # outflow of this lake feeds the next lake (river reach in between)
        sx["down"], sx["down_lag"] = LAKE_DOWN[sx["id"]]
    sx["out_rec"] = LS[sx["id"]]["out_rec"] is not None and not sx["out_site"] and sx["id"] != "L_LacdeJoux"   # Joux drains underground (karst)
    qo = (LS[sx["id"]]["out_rec"] if sx["out_rec"] else LS[sx["id"]]["out"]).dropna()
    sx["q_out_min"] = r(qo.quantile(0.02), 1) if len(qo) > 365 else None
    # outflow as a function of level, for the mitigation replay: slope dQ/dh (bounded to a response time of 3 to 60 days) and upper capacity envelope
    hq_ = pd.DataFrame({"h": LS[sx["id"]]["level"], "q": LS[sx["id"]]["out_rec"] if sx["out_rec"] else LS[sx["id"]]["out"]}).dropna()
    if len(hq_) > 365:
        A_ = sx["area"] * 1e6
        if sx["id"] == "L_Bielersee":   # Murten, Neuchatel and Biel form one reservoir regulated at Port
            A_ = sum(z["area"] for z in sites if z["id"] in ("L_Murtensee", "L_LacdeNeuchâtel", "L_Bielersee")) * 1e6
        k_ = float(np.polyfit(hq_.h, hq_.q, 1)[0]); sx["dqdh"] = r(min(max(k_, A_ / (60 * 86400)), A_ / (3 * 86400)), 1)
        bins = (hq_.h / 0.05).round() * 0.05; env = hq_.q.groupby(bins).quantile(0.99).cummax()
        sx["cap_h"] = [r(x, 2) for x in env.index]; sx["cap_q"] = [r(x, 1) for x in env.values]
byid = {sx["id"]: sx for sx in sites}
lakes_s = [sx for sx in sites if sx["kind"] == "lake"]
regs = {sx["id"] for sx in lakes_s if sx["out_site"] or sx["out_rec"]}
out_sites = {byid[l]["out_site"]: l for l in regs if byid[l]["out_site"]}
# river reaches below each regulated lake, until the next lake outlet (3 reaches at most); 1 day per reach
for sx in lakes_s:
    sx["dstream"] = []
    if sx["id"] not in regs or not sx["out_site"]:
        continue
    cur_s, hop = sx["out_site"], 0
    while cur_s and hop < 3 and cur_s in RQ:
        if hop > 0 and cur_s in out_sites:
            break
        sx["dstream"].append(dict(id=cur_s, lag=hop)); ctl.setdefault(cur_s, []).append(dict(lake=sx["id"], lag=hop)); cur_s = byid.get(cur_s, {}).get("down"); hop += 1
# lake systems: regulated lakes plus the lakes that receive their outflow, linked by LAKE_DOWN / regulation table
edge = {l: (byid[l]["down"], byid[l]["down_lag"]) for l in regs if str(byid[l].get("down") or "").startswith("L_") and byid[l]["down"] in byid}
parent = {}
def find(a):
    parent.setdefault(a, a)
    while parent[a] != a:
        parent[a] = parent[parent[a]]; a = parent[a]
    return a
for l in regs: find(l)
for a, (b2, _) in edge.items(): parent[find(a)] = find(b2)
comp = {}
for l in list(parent): comp.setdefault(find(l), []).append(l)
def depth(l, seen=()):
    return 0 if l not in edge or edge[l][0] in seen else 1 + depth(edge[l][0], seen + (l,))
for c in comp.values():
    c.sort(key=lambda l: -depth(l))                      # upstream first
sysof = {l: c for c in comp.values() for l in c}
for sx in sites:
    if sx["kind"] == "lake":
        sx["sys_lakes"] = sysof.get(sx["id"], [])
    else:
        sx["ctl"] = ctl.get(sx["id"], [])
        L = []
        for c in sx["ctl"]:
            for l in sysof.get(c["lake"], [c["lake"]]):
                if l not in L: L.append(l)
        sx["sys_lakes"] = L
# daily series of every system member (same dates for all): the page cuts the window of each event out of them
def rl(a, k): return [None if (v is None or not np.isfinite(v)) else round(float(v), k) for v in a]
SYS = []
for l in sorted({x for c in comp.values() for x in c}):
    d = LS[l]
    SYS.append(dict(id=l, kind="lake", level=rl(d["level"].reindex(DAYS).values, 3), out=rl((d["out_rec"] if byid[l]["out_rec"] else d["out"]).reindex(DAYS).values, 1) if (byid[l]["out_site"] or byid[l]["out_rec"]) else None,
                    net=rl(d["net"].reindex(DAYS).values, 1), netmod=rl(d["netmod"].reindex(DAYS).values, 1)))
stn = sorted({d["id"] for sx in lakes_s for d in sx["dstream"]})
for st_ in stn:
    SYS.append(dict(id=st_, kind="station", q=rl(RQ[st_].reindex(DAYS).values, 1), mod=rl(MODS[st_].values, 1) if MODS.get(st_) is not None else None))
# upstream context of every event (not changed by a manoeuvre)
for sx in sites:
    sid = sx["id"]
    for kind, h in (("flood", 21), ("drought", 30)):
        for e in events[sid][kind]:
            e["up"] = {u: window(RQ[u], pd.Timestamp(e["date"]), h) for u in sorted(sx.get("up", []), key=lambda u: -(byid[u].get("area") or 0))[:3] if u in RQ}

# ---------- uncertainty from the events: model peak error on the 10 largest floods
for s in sites:
    ev = events[s["id"]]["flood"]
    if s["kind"] == "river" and s["model_valid"]:
        err = []
        for e in ev:
            if e["mod"]:
                c = len(e["obs"]) // 2
                oa, ma = np.array(e["obs"][c - 3:c + 4], dtype=float), np.array(e["mod"][c - 3:c + 4], dtype=float)
                if np.isfinite(oa).any() and np.isfinite(ma).any() and np.nanmax(oa) > 0: err.append(100 * (np.nanmax(ma) / np.nanmax(oa) - 1))
        s["peak_err_pct"] = r(np.nanmedian(err), 0) if err else None
        s["n_events_mod"] = len(err)

# ---------- geo
lakes = gpd.read_file(ROOT / "data/Level1/catchments/lakes.gpkg"); border = gpd.read_file(ROOT / "data/Level1/catchments/country.gpkg")
lakes = lakes[lakes.area_km2 > 2].copy(); lakes["geometry"] = lakes.geometry.simplify(150)
border["geometry"] = border.geometry.simplify(500)


def rings(geom):
    out = []
    for p in (geom.geoms if hasattr(geom, "geoms") else [geom]):
        out.append([[round(x / 1000, 2), round(y / 1000, 2)] for x, y, *_ in p.exterior.coords])
    return out


geo = dict(border=[rg for g in border.geometry for rg in rings(g)], lakes=[dict(name=n, area=round(a, 1), rings=rings(g)) for n, a, g in zip(lakes.Gewaessername, lakes.area_km2, lakes.geometry)])
_net = json.loads((ROOT / "data/Level1/river_network.json").read_text())   # from build_river_network.py
GEO_RIVERS = [dict(type="river", cls=c, paths=[p for p, k in zip(_net["paths"], _net["cls"]) if k == c]) for c in (0, 1, 2)]
LAKEPOLY = {"Léman": "Le Léman", "Lac de Neuchâtel": "Lac de Neuchâtel", "Sempachersee": "Sempacher See", "Baldeggersee": "Baldegger See", "Ägerisee": "Aegerisee"}
for s in sites:
    if s["kind"] == "lake":
        nm = LAKEPOLY.get(s["name"], s["name"])
        m = lakes[lakes.Gewaessername == nm]
        if len(m):
            c = m.geometry.iloc[m.area_km2.argmax()].representative_point(); s["x"], s["y"] = round(c.x / 1000, 2), round(c.y / 1000, 2); s["poly"] = nm

META = [{"label": "Build script", "value": "src/dashboard/build_dashboard_data.py"}, {"label": "Observations", "value": "BAFU daily means (hydrodaten.admin.ch), refreshed to " + str(END.date())},
        {"label": "Model", "value": "Regional LightGBM v3 (natural flow) and lake water balance; skill from spatial cross-validation"}]
files = {
    "sites": sites,
    "status": [dict(id=k, start=str(START.date()), s=v, **({"wt": wtstatus[k]} if k in wtstatus else {})) for k, v in status.items()],
    "recent": [dict(id=k, end=str(END.date()), n=RECENT, **v) for k, v in recent.items()],
    "weekly": [dict(id=k, **v) for k, v in weekly.items()],
    "events": [dict(id=k, **v) for k, v in events.items()],
    "geo": [dict(type="border", rings=geo["border"])] + [dict(type="lake", name=l["name"], area=l["area"], rings=l["rings"]) for l in geo["lakes"]] + GEO_RIVERS,
    "wtval": [dict(id=k, **v) for k, v in wtval.items()],
    "sys": SYS,
}
def clean(o):
    """NaN and inf are not JSON: replace by null (the type refuses them)."""
    if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)): return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.bool_,)): return bool(o)
    return o


for name, rows in files.items():
    (OUT / f"{name}.json").write_text(json.dumps({"rows": clean(rows), "meta": META}, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    print(name, len(rows), "rows", (OUT / f"{name}.json").stat().st_size // 1024, "KB")
print(len(sites), "sites:", sum(s["kind"] == "river" for s in sites), "rivers,", sum(s["kind"] == "lake" for s in sites), "lakes;", "no coordinates:", [s["name"] for s in sites if "x" not in s])
