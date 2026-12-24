"""Evaluation of the hybrid model of hybrid_aare.py against LightGBM on the Aare down to Thun (see that file for the design).

Run from the project root: python src/hybrid_aare.py eval
Outputs: data/Level2/hybrid/*.csv, figures/hybrid_aare_*.png
"""
import io

import geopandas as gpd
import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
import torch
from scipy.optimize import lsq_linear

import hybrid_aare as H

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

LAKE_UNITS = H.UNITS_BRIENZ + H.UNITS_THUN
TARGETS = list(H.GAUGES)


def m3s(q_mm, st):
    return q_mm * H.D.loc[st, "area_km2"].to_numpy(float) / 86.4


TAG = ""   # variant of the trained networks (e.g. "_gd_hr_lq"): networks net{TAG}_s*.pt, outputs with the same suffix


# ---------------------------------------------------------------- hybrid
def run_hybrid(st, ref, dP=1.0, dT=0.0):
    """Mean over the seeds. Returns DataFrames (days x stations): discharge m3/s, swe mm, glacier mass balance mm/d."""
    nets = []
    for f in sorted(H.OUT.glob(f"net{TAG}_s[012].pt")):
        n = H.ParamNet(len(H.STATIC), H.PARAMS_HR if "_hr" in TAG else H.PARAMS); n.load_state_dict(torch.load(f)); n.eval(); nets.append(n)
    assert len(nets) == 3, "train seeds 0, 1, 2 first"
    A = H.attributes(st, ref); frac, ice = map(torch.from_numpy, H.band_fractions(st))
    cap = torch.from_numpy(H.D.loc[st, "hpn_res"].to_numpy(np.float32)); dzb = H.band_offsets(st)
    P, TB, PET = H.forcing(st, dP, dT); sins, summer = H.season()
    with torch.no_grad():
        dyn = H.glacier_state(*H.glacier_dyn(st), 0) if "_gd" in TAG else None
        hp = (torch.from_numpy(H.D.loc[st, "hpn_qs"].to_numpy(np.float32)), torch.from_numpy((H.dates.dayofweek >= 5).astype(np.float32))) if "_hr" in TAG else None
        out = [H.simulate(P, TB, PET, sins, summer, frac, ice, cap, dzb, n(A), dyn=dyn, hp=hp) for n in nets]
    q, swe, mb = (sum(o[k] for o in out).numpy() / len(out) for k in range(3))
    frame = lambda v: pd.DataFrame(v, index=H.dates, columns=st)  # noqa: E731
    return frame(m3s(q, st)), frame(swe), frame(mb)


# ---------------------------------------------------------------- lakes
NCOEF = 9


def rule_features(h, doy, qin, qin7):
    """Outflow rule: seasonal target level (harmonics), level, level^2 above the mean, inflow of the day and mean inflow of the last 7 days."""
    w = 2 * np.pi * doy / 365.25
    one = np.ones_like(h)
    return np.stack([one, np.sin(w) * one, np.cos(w) * one, np.sin(2 * w) * one, np.cos(2 * w) * one, h, np.maximum(h, 0) ** 2, qin * one, qin7 * one], -1)


def inflow_proxy():
    """Observed inflow to each lake from the upstream gauges, scaled so that its mean equals the mean outflow (training days)."""
    q = {s: H.read_station(s, "Q").reindex(H.dates) for s in ("2019", "2109", "2457", "2646", "2030")}
    ok = H.training_days()
    b = q["2019"] + q["2109"]; b = b * (q["2457"][ok].mean() / b[ok].mean())
    t = q["2457"] + q["2646"] * ((q["2030"][ok].mean() - q["2457"][ok].mean()) / q["2646"][ok].mean())
    return {"Brienz": b, "Thun": t}


def fit_rules():
    """Outflow as a function of level, inflow and season, constrained least squares on the training days (outflow cannot decrease with level or inflow)."""
    rules, proxy = {}, inflow_proxy()
    for name, (lev, area, out) in H.LAKES.items():
        h = H.read_station(lev, "W").reindex(H.dates); q = H.read_station(out, "Q").reindex(H.dates)
        qin = proxy[name]; q7 = qin.rolling(7, min_periods=7).mean()
        ok = H.training_days() & h.notna().to_numpy() & q.notna().to_numpy() & qin.notna().to_numpy() & q7.notna().to_numpy()
        h0 = float(h[ok].mean())
        lower = np.r_[np.full(5, -np.inf), 0.0, 0.0, 0.0, 0.0]
        coef = lsq_linear(rule_features(h[ok].to_numpy() - h0, H.dates[ok].dayofyear.to_numpy(), qin[ok].to_numpy(), q7[ok].to_numpy()), q[ok].to_numpy(),
                          bounds=(lower, np.full(NCOEF, np.inf))).x
        rules[name] = dict(h0=h0, coef=coef, area=area, level=h, proxy=qin)
    return rules


def route_lake(rule, inflow):
    """Daily water balance with the fitted outflow rule; free run from the first observed level."""
    h = float(rule["level"].dropna().iloc[0]) - rule["h0"]; doy = H.dates.dayofyear.to_numpy()
    qi = np.nan_to_num(inflow.to_numpy()); q7 = pd.Series(qi).rolling(7, min_periods=1).mean().to_numpy()
    out, lev = np.zeros(len(qi)), np.zeros(len(qi))
    for i in range(len(qi)):
        qd = 0.0
        for _ in range(8):
            q = max(float(rule_features(np.float64(h), doy[i], qi[i], q7[i]) @ rule["coef"]), 0.0)
            h += (qi[i] - q) * 10800.0 / rule["area"]; qd += q / 8
        out[i], lev[i] = qd, h + rule["h0"]
    return pd.Series(out, H.dates), pd.Series(lev, H.dates)


def semi_distributed(q_units, rules):
    q_brienz, h_brienz = route_lake(rules["Brienz"], q_units[H.UNITS_BRIENZ].sum(axis=1))
    q_thun, h_thun = route_lake(rules["Thun"], q_brienz + q_units[H.UNITS_THUN].sum(axis=1))
    return {"2457": q_brienz, "2030": q_thun}, {"Brienz": h_brienz, "Thun": h_thun}


def lake_report(rules, lakes_h, lakes_q):
    """Levels: rule driven by observed upstream flows (tests the rule alone) and by the hybrid (whole chain), against the seasonal mean level."""
    rows = []
    for name, (lev, _, outst) in H.LAKES.items():
        obs, qo = rules[name]["level"], H.read_station(outst, "Q").reindex(H.dates)
        clim = obs[H.training_days()].groupby(H.dates[H.training_days()].dayofyear).mean()
        clim = pd.Series(clim.reindex(H.dates.dayofyear).interpolate().to_numpy(), H.dates)
        q_rule, h_rule = route_lake(rules[name], rules[name]["proxy"])
        for per, mask in PERIODS.items():
            d = pd.DataFrame({"o": obs, "rule": h_rule, "hyb": lakes_h[name], "clim": clim, "qo": qo, "q_rule": q_rule, "q_hyb": lakes_q[outst]}).dropna()
            d = d[mask(d.index) & (d.index >= "2000-01-01")]
            rm = lambda c: float(np.sqrt(((d[c] - d.o) ** 2).mean()))  # noqa: E731
            ns = lambda c: float(1 - ((d.qo - d[c]) ** 2).sum() / ((d.qo - d.qo.mean()) ** 2).sum())  # noqa: E731
            rows.append(dict(lake=name, period=per, rmse_rule_observed_inflow=rm("rule"), rmse_hybrid_inflow=rm("hyb"), rmse_seasonal_mean=rm("clim"),
                             nse_outflow_observed_inflow=ns("q_rule"), nse_outflow_hybrid=ns("q_hyb")))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- LightGBM
def features(st, dP=1.0, dT=0.0):
    """Features V8 (as q_v4_table.py and add_new_descriptors) for any station, with optional changes of the forcing."""
    p = H.rain[st] * dP; t = H.temp[st] + dT
    ph = H.physics(t.to_numpy(np.float32), p.to_numpy(np.float32), H.D.loc[st, "mean_z"].to_numpy(float), H.D.loc[st, H.BANDS].to_numpy(float),
                   H.D.loc[st, "lat"].to_numpy(float), H.dates.dayofyear.to_numpy())
    cal = H.calendar_frame(H.dates.to_numpy())
    frames = []
    for j, s in enumerate(st):
        sn = H.snow_model(t[s].to_numpy(), p[s].to_numpy()); sn.index = H.dates
        f = H.all_features(p[s], t[s], sn).join(H.feature_frame(H.dates, p[s], t[s], {k: v[:, j] for k, v in ph.items()}))
        d = H.D.loc[s]
        for c in ["area_km2", "mean_z", "mean_s", "min_z", "max_z", "AS_Siedlungsflaechen", "AS_Landwirtschaftsflaechen", "AS_bestockteFlaechen",
                  "AS_unproduktiveFlaechen", "rain_mean_annual_mm", *H.BANDS, "hpn_q", "hpn_qs", "hpn_res", "gs", "gs_z"]:
            f[c] = d[c]
        dz = 0.0065 * (d.gs_z - d.mean_z)
        f["gm7s"] = d.gs * np.maximum(f.Tmean7 - dz, 0); f["gm30s"] = d.gs * np.maximum(f.Tmean30 - dz, 0)
        for c in ("sat", "sunhol", "bridge"):
            f[c] = cal[c].to_numpy()
        f["dow"] = H.dates.dayofweek
        f["station"] = s
        frames.append(f.reset_index(names="date"))
    return pd.concat(frames, ignore_index=True)


def train_lgb(st):
    feats, params = H.EXP["V8"]
    d = H.X[H.X.station.isin(st) & H.X.Q.notna()]
    keep = d.date.isin(H.dates[H.training_days()]) & (d.date.dt.dayofyear % H.STRIDE == 0)
    return lgb.LGBMRegressor(**params).fit(d.loc[keep, feats], d.loc[keep, "y"])


def run_lgb(model, st, dP=1.0, dT=0.0):
    f = features(st, dP, dT); feats, _ = H.EXP["V8"]
    f["q"] = np.clip(model.predict(f[feats]), 0, None) ** 2 * f.area_km2 / 86.4
    q = f.pivot(index="date", columns="station", values="q").reindex(columns=st)
    q.loc[q.index < "2000-01-01"] = np.nan
    return q


# ---------------------------------------------------------------- scores
PERIODS = {"warm dry years": lambda i: i.year.isin(H.WARM_DRY), "2024-2026": lambda i: (i.year >= 2024),
           "training years": lambda i: H.training_days()[H.dates.get_indexer(i)]}


def metrics(obs, sim, mask):
    d = pd.DataFrame({"o": obs, "m": sim}).dropna()
    d = d[mask(d.index) & (d.index >= "2000-01-01")]
    if len(d) < 300:
        return None
    o, m = d.o.to_numpy(), d.m.to_numpy(); e = 0.01 * o.mean(); lo, lm = np.log(o + e), np.log(m + e)
    ym = d.groupby(d.index.year).max()
    return dict(nse=1 - ((o - m) ** 2).sum() / ((o - o.mean()) ** 2).sum(), nse_log=1 - ((lo - lm) ** 2).sum() / ((lo - lo.mean()) ** 2).sum(),
                vol=100 * (m.mean() / o.mean() - 1), low=100 * (np.quantile(m, 0.05) / np.quantile(o, 0.05) - 1), peak=100 * (ym.m.mean() / ym.o.mean() - 1))


def score_table(sims, stations):
    rows = []
    for s in stations:
        obs = H.read_station(s, "Q").reindex(H.dates)
        for model, q in sims.items():
            if s not in q:
                continue
            for per, mask in PERIODS.items():
                r = metrics(obs, q[s], mask)
                if r:
                    rows.append(dict(station=s, model=model, period=per, **r))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- independent checks
def camels_swe(st):
    import zipfile
    z = zipfile.ZipFile(H.ROOT / "data/Level0/camels_ch/camels_ch.zip")
    raw = z.read(f"camels_ch/timeseries/observation_based/CAMELS_CH_obs_based_{st}.csv")
    return pd.read_csv(io.BytesIO(raw), index_col=0, parse_dates=True, encoding="latin-1")["swe(mm)"].dropna()


def swe_check(sim_swe, lgb_st=("2019", "2109")):
    """Catchment snow water equivalent against the CAMELS-CH series (SLF snow model, not used in any calibration here)."""
    st = list(lgb_st)
    ph = H.physics(H.temp[st].to_numpy(np.float32), H.rain[st].to_numpy(np.float32), H.D.loc[st, "mean_z"].to_numpy(float),
                   H.D.loc[st, H.BANDS].to_numpy(float), H.D.loc[st, "lat"].to_numpy(float), H.dates.dayofyear.to_numpy())
    rows = []
    for j, s in enumerate(st):
        ref = camels_swe(s); ref = ref[ref.index >= "2000-10-01"]
        for name, x in (("hybrid", sim_swe[s]), ("degree-day input of LightGBM", pd.Series(ph["swe"][:, j], H.dates))):
            x = x.reindex(ref.index)
            apr = (ref.index.month == 4) & (ref.index.day == 1)
            mr, mx = ref.groupby(ref.index.month).mean(), x.groupby(x.index.month).mean()
            rows.append(dict(station=s, model=name, apr1_ratio=x[apr].mean() / ref[apr].mean(), apr1_corr=np.corrcoef(x[apr], ref[apr])[0, 1],
                             peak_month_sim=int(mx.idxmax()), peak_month_ref=int(mr.idxmax()), daily_corr=np.corrcoef(x, ref)[0, 1]))
    return pd.DataFrame(rows)


def glacier_check(mb):
    """Simulated glacier mass balance against the GLAMOS geodetic balances of the glaciers in each gauged catchment."""
    gl = gpd.read_file(H.ROOT / "data/Level0/glamos/sgi2016/SGI_2016_glaciers.shp").to_crs(H.POLY.crs)
    key = next(c for c in gl.columns if c.lower().replace("_", "-") == "sgi-id")
    pts = gl.geometry.representative_point()
    lines = [l for l in open(H.ROOT / "data/Level0/glamos/volumechange.csv", encoding="latin-1").read().splitlines() if l[:1] in "AB" and "," in l]
    v = []
    for l in lines:
        c = l.split(",")
        try:
            v.append(dict(id=c[0], y0=int(c[3][:4]), y1=int(c[4][:4]), area=float(c[5]), b=float(c[11])))
        except (ValueError, IndexError):
            continue
    v = pd.DataFrame(v); v = v[(v.y0 >= 1998) & (v.y1 - v.y0 >= 5)]
    v["span"] = v.y1 - v.y0
    v = v.sort_values("span").groupby("id").tail(1)
    hy = mb.groupby(mb.index.year + (mb.index.month >= 10)).sum() / 1000.0      # m w.e. per hydrological year
    rows = []
    for s in ["2019", "2109", "2646", "2030"]:
        ids = set(gl[key][pts.within(H.POLY.geometry.loc[s].buffer(0))])
        d = v[v.id.isin(ids)]
        if d.empty:
            continue
        units = LAKE_UNITS if s == "2030" else [s]
        w = (H.D.loc[units, "gs"] * H.D.loc[units, "area_km2"]).to_numpy(float)
        series = pd.Series((hy[units].to_numpy() * w).sum(1) / w.sum(), hy.index)
        sim = np.array([series.loc[r.y0 + 1:r.y1].mean() for r in d.itertuples()])
        rows.append(dict(station=s, glaciers=len(d), area_km2=d.area.sum(), years=f"{int(d.y0.median())}-{int(d.y1.median())}",
                         observed_m_we=float(np.average(d.b, weights=d.area)), simulated_m_we=float(np.average(sim, weights=d.area))))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- response checks
def response(base, wetter, warmer, stations, label):
    rows = []
    m = (H.dates >= "2000-10-01") & (H.dates <= "2025-09-30")
    for s in stations:
        q, qp, qt = base[s][m], wetter[s][m], warmer[s][m]
        hy = q.index.year + (q.index.month >= 10); doy = (q.index - pd.to_datetime([f"{y - 1}-10-01" for y in hy])).days.to_numpy()
        ct = lambda x: float(((x * doy).groupby(hy).sum() / x.groupby(hy).sum()).mean())  # noqa: E731
        rows.append(dict(station=s, model=label, rain10_volume_pct=100 * (qp.sum() / q.sum() - 1),
                         rain10_days_with_less_water_pct=100 * float((qp < 0.99 * q).mean()),
                         warm2_volume_pct=100 * (qt.sum() / q.sum() - 1), warm2_timing_days=ct(qt) - ct(q)))
    return rows


def evaluate():
    torch.set_num_threads(4)
    train_st = H.training_stations()
    all_units = sorted(set(TARGETS + LAKE_UNITS + train_st))
    rules = fit_rules()
    q, swe, mb = run_hybrid(all_units, train_st)
    lakes_q, lakes_h = semi_distributed(q, rules)
    semi = pd.concat([q[["2019", "2109", "2646"]], pd.DataFrame(lakes_q)], axis=1)
    model = train_lgb(train_st)
    lstations = sorted(set(TARGETS + train_st))
    g = run_lgb(model, lstations)
    sims = {"hybrid (with lakes)": semi, "hybrid (lumped)": q[TARGETS], "LightGBM": g[TARGETS]}
    t = score_table(sims, TARGETS); t.to_csv(H.OUT / f"scores_aare{TAG}.csv", index=False, float_format="%.3f")
    print("\n=== Aare down to Thun, left out of training ===")
    print(t[t.period != "training years"].set_index(["station", "period", "model"]).sort_index().round(2).to_string())
    o = score_table({"hybrid": q[train_st], "LightGBM": g[train_st]}, train_st); o.to_csv(H.OUT / f"scores_other{TAG}.csv", index=False, float_format="%.3f")
    a = o.assign(low=o.low.abs(), peak=o.peak.abs(), vol=o.vol.abs()).groupby(["period", "model"])[["nse", "nse_log", "vol", "low", "peak"]].median()
    print("\n=== other stations (in training, different years): medians ===\n", a.round(3).to_string())

    lr = lake_report(rules, lakes_h, lakes_q); lr.to_csv(H.OUT / f"scores_lakes{TAG}.csv", index=False, float_format="%.3f")
    print("\n=== lakes (level RMSE in m; outflow NSE) ===\n", lr.round(3).to_string(index=False))

    sc = swe_check(swe); sc.to_csv(H.OUT / f"check_swe{TAG}.csv", index=False, float_format="%.3f")
    print("\n=== snow (CAMELS-CH) ===\n", sc.round(2).to_string(index=False))
    gc = glacier_check(mb); gc.to_csv(H.OUT / f"check_glacier{TAG}.csv", index=False, float_format="%.3f")
    print("\n=== glacier mass balance (GLAMOS geodetic), m w.e. per year ===\n", gc.round(2).to_string(index=False))

    rows = []
    qw = run_hybrid(all_units, train_st, dP=1.1)[0]; qt = run_hybrid(all_units, train_st, dT=2.0)[0]
    sw = pd.DataFrame(semi_distributed(qw, rules)[0]); st_ = pd.DataFrame(semi_distributed(qt, rules)[0])
    rows += response(semi, pd.concat([qw[["2019", "2109", "2646"]], sw], axis=1), pd.concat([qt[["2019", "2109", "2646"]], st_], axis=1), TARGETS, "hybrid")
    rows += response(g, run_lgb(model, TARGETS, dP=1.1), run_lgb(model, TARGETS, dT=2.0), TARGETS, "LightGBM")
    r = pd.DataFrame(rows).sort_values(["station", "model"]); r.to_csv(H.OUT / f"check_response{TAG}.csv", index=False, float_format="%.3f")
    print("\n=== response to +10 % rain and +2 deg C ===\n", r.round(2).to_string(index=False))

    semi.join(g[TARGETS].add_suffix("_lgb")).to_csv(H.OUT / f"discharge_aare{TAG}.csv", float_format="%.3f")
    figures(semi, g, lakes_h, rules)


def figures(semi, g, lakes_h, rules):
    obs = H.read_station("2030", "Q").reindex(H.dates)
    years = [2003, 2018, 2022, 2024]
    fig, ax = plt.subplots(len(years), 2, figsize=(13, 2.5 * len(years)), constrained_layout=True)
    for k, y in enumerate(years):
        m = H.dates.year == y
        ax[k, 0].plot(H.dates[m], obs[m], "k", lw=1.1, label="observed")
        ax[k, 0].plot(H.dates[m], semi["2030"][m], lw=1, color="#1b6ca8", label="hybrid")
        ax[k, 0].plot(H.dates[m], g["2030"][m], lw=1, color="#d1700f", label="LightGBM")
        ax[k, 0].set_ylabel(f"{y}\nAare Thun (m$^3$/s)")
        ax[k, 1].plot(H.dates[m], rules["Thun"]["level"][m], "k", lw=1.1)
        ax[k, 1].plot(H.dates[m], lakes_h["Thun"][m], lw=1, color="#1b6ca8")
        ax[k, 1].set_ylabel("Thunersee level (m)")
    ax[0, 0].legend(frameon=False, ncol=3)
    fig.suptitle("Aare at Thun, left out of training (2003, 2018, 2022: warm dry years, also excluded in time)")
    fig.savefig(H.ROOT / f"figures/hybrid_aare_thun{TAG}.png", dpi=130)
    plt.close(fig)
