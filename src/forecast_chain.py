"""Forecast chain, first version: regional discharge model (LightGBM, features V8) driven by MeteoSwiss history, preliminary daily grids and the ICON-CH2-EPS ensemble.

Weather per station catchment (daily):
  - history: final RhiresD/TabsD (to 30 Nov 2026), then the preliminary daily grids (data/Level2/catchment_*_prelim_daily.csv, from catchment_prelim.py);
  - forecast: the archived ICON-CH2-EPS run (data/Level0/icon_ch2_eps/icon-ch2-eps_YYYYMMDDHH.npz, from archive_icon.py), 21 members.
    Precipitation of day D is the total from 06 UTC of D-1 to 06 UTC of D (the RhiresD convention); temperature of day D is the mean of 00-24 UTC.
    Only complete days are used; the first day, which starts before the run, takes the last 6 h from ICON and the first 18 h from the preliminary
    value of the day before (an approximation, flagged in the output).
Model: LightGBM V8 of hybrid_aare_eval.features, trained on all stations with discharge, 2000-2025 (production-like, no station left out).
The model gives natural discharge; no lakes, diversions or hydropower (see the report). Nowcast check: days after 30 Nov with the preliminary grids against BAFU.

Run from the project root: python src/forecast_chain.py [YYYYMMDDHH]
Outputs: data/Level2/forecast/forecast_{run}.csv, forecast_members_{run}.csv, data/Level2/forecast/nowcast_check_{run}.csv, nowcast_series_{run}.csv (daily raw and calibrated discharge since 1 Dec), figures/forecast_{run}.png
"""
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hybrid_aare as H  # noqa: E402
import hybrid_aare_eval as E  # noqa: E402
from q_v4_calibrate import calibrate  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = H.ROOT
RHO = 0.8   # daily decay of the last measured residual (tested 0.5 to 0.97 on 2024-2026: best NSE at lags 1 to 7 days)
WINDOW_START = "2024-09-01"   # spin-up of the snow and ice state before the forecast; shorter than the training history
OUTD = ROOT / "data/Level2/forecast"


def icon_daily(z, st, run):
    """Daily precipitation (06-06 UTC, label = end day) and mean temperature (00-24 UTC) per member: DataFrames date x station per member."""
    steps = list(z["steps"]); stations = list(z["stations"]); cols = [stations.index(s) for s in st]
    p, t = z["tot_prec"][:, :, cols].astype(float), z["t_2m"][:, :, cols].astype(float) - 273.15
    day0 = pd.Timestamp(str(z["run"])[:10]).normalize(); P, T, flags = {}, {}, {}
    for m in range(p.shape[0]):
        pr, te = {}, {}
        for k in range(0, 6):
            d = day0 + pd.Timedelta(days=k)            # temperature of day d: steps 24k .. 24k+24
            a, b = steps.index(24 * k) if 24 * k in steps else None, steps.index(24 * k + 24) if 24 * k + 24 in steps else None
            if a is not None and b is not None:
                te[d] = np.trapezoid(t[m, a:b + 1], dx=1.0, axis=0) / (b - a)
            if 24 * k + 6 in steps and 24 * k + 30 in steps:
                pr[d + pd.Timedelta(days=1)] = p[m, steps.index(24 * k + 30)] - p[m, steps.index(24 * k + 6)]
        P[m], T[m] = pd.DataFrame(pr, index=st).T, pd.DataFrame(te, index=st).T
        # first day (label day0): last 6 h from ICON, the first 18 h unknown: filled by the caller
        P[m].loc[day0] = p[m, steps.index(6)] - p[m, steps.index(0)]
    return {m: P[m].sort_index() for m in P}, {m: T[m].sort_index() for m in T}


def weather(st, z):
    """History and ICON members, DataFrames per member (index dates, columns stations)."""
    rain0, tabs0 = H.rain[st].astype(float), H.temp[st].astype(float)
    pr = pd.read_csv(ROOT / "data/Level2/catchment_rain_prelim_daily.csv", index_col=0, parse_dates=True)[st]
    pt = pd.read_csv(ROOT / "data/Level2/catchment_tabs_prelim_daily.csv", index_col=0, parse_dates=True)[st]
    last = rain0.index.max()
    rain_h = pd.concat([rain0, pr[pr.index > last]]); tabs_h = pd.concat([tabs0, pt[pt.index > last]])
    P, T = icon_daily(z, st, None); day0 = min(P[0].index)
    out = {}
    for m in P:
        rp = P[m].copy()
        prev = rain_h.loc[:day0 - pd.Timedelta(days=1)].iloc[-1]                        # preliminary value of the day before the run day
        rp.loc[day0] = rp.loc[day0] + 0.75 * prev                                    # approximation for 22 Dec 06 UTC to 23 Dec 00 UTC
        # days after the run day: complete ICON days only
        r = pd.concat([rain_h[rain_h.index < day0], rp[rp.index >= day0]]); t = pd.concat([tabs_h[tabs_h.index < day0], T[m][T[m].index >= day0]])
        n = min(r.index.max(), t.index.max()); out[m] = (r.loc[:n], t.loc[:n])
    return out, day0, rain_h, tabs_h


def predict(model, st, rain, tabs):
    """Discharge (m3/s) from the model for one weather series; a window from WINDOW_START, the other module state is restored afterwards."""
    keep = (H.rain, H.temp, H.dates)
    try:
        idx = rain.index[rain.index >= WINDOW_START]
        H.rain, H.temp, H.dates = rain.loc[idx].copy(), tabs.loc[idx].copy(), idx
        f = E.features(st); feats, _ = H.EXP["V8"]
        q = np.clip(model.predict(f[feats]), 0, None) ** 2 * f.area_km2 / 86.4
        return f.assign(q=q).pivot(index="date", columns="station", values="q").reindex(columns=st)
    finally:
        H.rain, H.temp, H.dates = keep


def main(run="2026122300"):
    OUTD.mkdir(parents=True, exist_ok=True)
    z = np.load(ROOT / f"data/Level0/icon_ch2_eps/icon-ch2-eps_{run}.npz")
    st = [s for s in z["stations"] if s in H.rain.columns and s in H.D.index and s in set(H.X.station)]
    feats, params = H.EXP["V8"]
    d = H.X[H.X.Q.notna() & H.X.station.isin(st) & (H.X.date.dt.year <= 2025) & (H.X.date.dt.year >= 2000) & (H.X.date.dt.dayofyear % H.STRIDE == 0)]
    model = lgb.LGBMRegressor(**params).fit(d[feats], d["y"]); print("trained on", len(d), "rows,", len(st), "stations", flush=True)
    wx, day0, rain_h, tabs_h = weather(st, z)
    hist = predict(model, st, rain_h, tabs_h)                                            # history with the observed (prelim) weather
    members = {m: predict(model, st, *wx[m]) for m in wx}; print("members done", flush=True)
    fdays = [dd for dd in members[0].index if dd >= day0]
    # local calibration (model B, fitted on the spatial-CV predictions of 1999-2025) and the last measurement (AR(1) decay of the log residual)
    cv = pd.read_csv(ROOT / "data/Level2/q_v5/cv_predictions.csv", dtype={"station": str}, parse_dates=["date"])[["station", "date", "Q", "pred"]]
    cv = cv[cv.station.isin(st) & (cv.date <= "2025-12-31")]
    obs = {s_: H.read_station(s_, "Q") for s_ in st}
    new = []
    for m in sorted(members):
        q = members[m].loc["2026-01-01":]
        for s_ in st:
            new.append(pd.DataFrame({"station": s_, "date": q.index, "pred": q[s_].to_numpy(), "member": m, "Q": obs[s_].reindex(q.index).where(q.index < day0).to_numpy()}))
    cal = calibrate(pd.concat([cv.assign(member=-1)] + new, ignore_index=True), "2025-12-31", 2, True, 10, cal=True)
    cal = cal.sort_values(["station", "member", "date"])
    out = []
    for s_, g in cal.groupby("station"):
        o = obs[s_][obs[s_].index < day0].dropna()
        if o.empty:
            continue
        t0 = o.index[-1]; h0 = g[(g.member == 0) & (g.date == t0)]
        r0 = float(np.log(o.iloc[-1] + h0.eps.iloc[0]) - np.log(h0.cal.iloc[0] + h0.eps.iloc[0])) if len(h0) else 0.0
        lag = (g.date - t0).dt.days.clip(lower=0).to_numpy()
        g = g.assign(nc=np.maximum(np.exp(np.log(g.cal + g.eps) + RHO ** lag * r0 * (g.date > t0)) - g.eps, 0), lag_days=lag, t_last_obs=t0.date())
        out.append(g)
    cal = pd.concat(out)
    rows = []
    for (s_, dd), g in cal[cal.date >= day0].groupby(["station", "date"]):
        v = g.sort_values("member")
        rows.append(dict(station=s_, date=dd.date(), q_raw_ctrl=v.pred.iloc[0], q_cal_ctrl=v.cal.iloc[0], q_ctrl=v.nc.iloc[0], q10=np.percentile(v.nc, 10), q50=np.percentile(v.nc, 50), q90=np.percentile(v.nc, 90),
                         q_max=v.nc.max(), days_since_last_obs=int(v.lag_days.iloc[0]), approx_first_day=(dd == day0)))
    import flood_alerts   # peak-corrected columns (qp_*) and alert levels
    flood_alerts.add_columns(pd.DataFrame(rows)).to_csv(OUTD / f"forecast_{run}.csv", index=False, float_format="%.3f")
    cal[cal.date >= day0][["station", "date", "member", "nc"]].rename(columns={"nc": "q"}).to_csv(OUTD / f"forecast_members_{run}.csv", index=False, float_format="%.3f")   # every member, for routing through the lakes
    ncal = cal[cal.member == 0].set_index(["station", "date"])
    Qm = np.stack([cal[cal.member == m].pivot(index="date", columns="station", values="nc").reindex(index=pd.DatetimeIndex(fdays), columns=st).to_numpy() for m in sorted(members)])
    # nowcast check: days of December with the preliminary grids against BAFU: raw model, calibrated, calibrated with yesterday's measurement
    hc = cal[(cal.member == 0) & (cal.date >= "2026-12-01") & (cal.date < day0)].copy(); rows = []
    hc[["station", "date", "pred", "cal"]].rename(columns={"pred": "q_raw", "cal": "q_cal"}).to_csv(OUTD / f"nowcast_series_{run}.csv", index=False, float_format="%.3f")   # daily series of December (preliminary grids), for the dashboard
    for s_, g in cal[cal.member == 0].groupby("station"):
        o = obs[s_].reindex(g.date).to_numpy(); r = np.log(o + g.eps.to_numpy()) - np.log(g.cal.to_numpy() + g.eps.to_numpy())
        g = g.assign(obs=o, nc1=np.maximum(np.exp(np.log(g.cal + g.eps) + RHO * pd.Series(r, index=g.index).shift(1)) - g.eps, 0))
        g = g[(g.date >= "2026-12-01") & (g.date < day0)].dropna(subset=["obs", "nc1"])
        if len(g) < 15:
            continue
        nse = lambda m: 1 - ((g.obs - m) ** 2).sum() / ((g.obs - g.obs.mean()) ** 2).sum()  # noqa: E731
        rows.append(dict(station=s_, n=len(g), obs_mean=g.obs.mean(), bias_raw_pct=100 * (g.pred.mean() / g.obs.mean() - 1), bias_cal_pct=100 * (g.cal.mean() / g.obs.mean() - 1),
                         corr_raw=np.corrcoef(g.obs, g.pred)[0, 1], corr_cal=np.corrcoef(g.obs, g.cal)[0, 1], nse_raw=nse(g.pred), nse_cal=nse(g.cal), nse_cal_last_obs=nse(g.nc1)))
    nc = pd.DataFrame(rows); nc.to_csv(OUTD / f"nowcast_check_{run}.csv", index=False, float_format="%.3f")
    valid = pd.DataFrame(__import__("json").load(open(ROOT / "data/Level2/dashboard_v2/sites.json"))["rows"]).query("model_valid==True").id.astype(str)
    v = nc[nc.station.isin(valid)]
    print(f"nowcast 1-22 Dec, {len(v)} domain-C stations (median):"); print(v[["bias_raw_pct", "bias_cal_pct", "corr_raw", "corr_cal", "nse_raw", "nse_cal", "nse_cal_last_obs"]].median().round(2).to_string())
    # figure
    show = [("2152", "Reuss Luzern"), ("2030", "Aare Thun"), ("2009", "Rhone Porte du Scex"), ("2056", "Reuss Seedorf")]
    fig, ax = plt.subplots(len(show), 1, figsize=(10, 2.6 * len(show)), constrained_layout=True)
    for a, (s, nm) in zip(ax, show):
        if s not in st:
            continue
        o = H.read_station(s, "Q"); o = o[o.index >= "2026-11-20"]
        a.plot(o.index, o, "k", lw=1.2, label="observed (BAFU)"); h = ncal.loc[s].cal; h = h[(h.index >= "2026-11-20") & (h.index < day0)]; a.plot(h.index, h, color="#1b6ca8", lw=1, label="calibrated model, observed weather")
        j = st.index(s); fd = pd.DatetimeIndex(fdays); a.fill_between(fd, [np.percentile(Qm[:, i, j], 10) for i in range(len(fd))], [np.percentile(Qm[:, i, j], 90) for i in range(len(fd))], color="#c0392b", alpha=0.25, label="ICON ensemble 10-90 %")
        a.plot(fd, [np.percentile(Qm[:, i, j], 50) for i in range(len(fd))], color="#c0392b", lw=1.4, label="forecast median (calibrated, last measurement)"); a.axvline(day0, color="gray", ls=":"); a.set_ylabel(f"{nm} (m$^3$/s)")
    ax[0].legend(frameon=False, ncol=4, fontsize=8); fig.savefig(ROOT / f"figures/forecast_{run}.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main(*(sys.argv[1:2]))
