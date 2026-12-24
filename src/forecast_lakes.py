"""Lake level forecast, first version: Lake Lucerne (Reuss) and Lake Geneva (Rhone) from the discharge forecast of forecast_chain.py.

The lake is routed by water balance with the outflow rule fitted in hybrid_basins.py (outflow as a function of level, season, inflow and its 7-day mean;
constrained least squares on the training years). Inflow = the sum of the calibrated forecast discharges at the gauges upstream of the lake, scaled by the
ratio that makes the observed inflow proxy equal to the mean outflow on the training days (the part of the catchment without a gauge and the lake surface).
Start: the last observed daily level. One path per ICON member (the 21 members of the discharge forecast, forecast_members_{run}.csv); the band is the 10-90 % range of the 21 level paths.

Skill test (perfect inflow, all start days 2024-2026): the 1 to 5 day level error of the routing against persistence of the last level.

Run from the project root, after forecast_chain.py: python src/forecast_lakes.py [YYYYMMDDHH]
Outputs: data/Level2/forecast/lakes_{run}.csv, data/Level2/forecast/lake_skill.csv, figures/forecast_lakes_{run}.png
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
import hybrid_basins as B  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
OUTD = H.ROOT / "data/Level2/forecast"
OUTS = {}   # routed outflow per member of each lake (for the lake downstream)
STEPS = 8   # sub-steps per day, as in hybrid_aare_eval.route_lake


REFIT = "--refit" in sys.argv   # refit the outflow-correction decay and the skill table (slow, once in a while)
RHO_FILE = OUTD / "lake_rho.csv"
_RC = pd.read_csv(RHO_FILE) if RHO_FILE.exists() else pd.DataFrame(columns=["lake", "rho", "alpha"])
RHO_CACHE = dict(zip(_RC.lake, _RC.rho)); ALPHA_CACHE = dict(zip(_RC.lake, _RC.alpha)) if "alpha" in _RC.columns else {}   # alpha: shrinkage of the routed level change towards persistence (1 = no shrinkage)
RHO_OUT = 0.7   # daily decay of the outflow correction (observed outflow at the start minus the rule's outflow)
OUTLET = {"Lucerne": "2152", "Geneva": "2606", "Zürichsee": "2099", "Thunersee": "2030", "Brienzersee": "2457", "Walensee": "2104", "Zugersee": "2125", "Lago di Lugano": "2167", "Bielersee": "2029"}


def out_resid(rule, lake, t0, h0, qin_hist):
    """Observed outflow on day t0 minus the rule's outflow with the observed level and inflow of that day (None where the outflow is not measured)."""
    if lake not in OUTLET:
        return 0.0
    qo = H.read_station(OUTLET[lake], "Q")
    if t0 not in qo.index or np.isnan(qo[t0]):
        return 0.0
    q7 = float(np.mean(qin_hist[-7:]))
    return float(qo[t0] - E.rule_features(np.float64(h0 - rule["h0"]), t0.dayofyear, qin_hist[-1], q7) @ rule["coef"])


def route(rule, h0, doy, qin, qin7_start, resid=0.0):
    """Level and outflow after each day from the level h0 (m, absolute), for daily inflows qin (m3/s); qin7_start: inflows of the 6 days before the start."""
    h = h0 - rule["h0"]; hist = list(qin7_start); lev, out = [], []
    for i, qi in enumerate(qin):
        hist.append(qi); q7 = float(np.mean(hist[-7:])); qd = 0.0
        for _ in range(STEPS):
            q = max(float(E.rule_features(np.float64(h), doy[i], qi, q7) @ rule["coef"]) + resid * rule.get("rho", RHO_OUT) ** (i + 1), 0.0)
            h += (qi - q) * 86400 / STEPS / rule["area"]; qd += q / STEPS
        lev.append(h + rule["h0"]); out.append(qd)
    return np.array(lev), np.array(out)


LFEATS = ["h0", "dh1", "dh3", "dh7", "qin0", "qink", "qinm", "qin7", "sin", "cos", "wd", "k"]   # as lake_operation_learning.py without outflow features (--no-outflow)


def learned_model(lake):
    """Booster of the learned level change (src/lake_operation_learning.py --no-outflow), or None."""
    f = OUTD / "lake_learning_models" / f"{lake}_noq.txt"
    return lgb.Booster(model_file=str(f)) if f.exists() else None


def learned_levels(bst, lvl, t0, days, f, hist):
    """Level on every forecast day k days after the last observed day t0: h0 + the predicted change (one member). f: daily inflow of the forecast days, hist: inflows of the 6 days before t0 and t0."""
    r = lvl.reindex(pd.date_range(t0 - pd.Timedelta(days=8), t0)).interpolate(limit_direction="both"); h0 = float(r.iloc[-1]); rows = []
    for i, d in enumerate(days):
        k = (d - t0).days; doy = d.dayofyear
        rows.append([h0, h0 - r.iloc[-2], h0 - r.iloc[-4], h0 - r.iloc[-8], hist[-1], f[i], float(np.mean(f[:i + 1])), float(np.mean(hist[-7:])), np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25), d.dayofweek, k])
    return h0 + bst.predict(np.array(rows, dtype=float))


def skill(c, rule, scale, start="2024-01-01", end=None, raw_rows=False):
    """Perfect-inflow test: 1 to 5 day level error of the routing against persistence, every start day 2024-2026."""
    obs = rule["level"].dropna(); raw = sum(H.read_station(s, "Q").reindex(H.dates) for s in c["inflow"]) * scale
    xh = extra_hist(c) if c.get("lake") in EXTRA else None
    if xh is not None:
        raw = raw + xh
    rows = []; stop = pd.Timestamp(end) if end else H.dates[-1] - pd.Timedelta(days=6)
    for t0 in obs.index[(obs.index >= start) & (obs.index <= stop)]:
        days = pd.date_range(t0 + pd.Timedelta(days=1), periods=5)
        if not all(d in obs.index for d in days) or raw.loc[days].isna().any() or raw.loc[t0 - pd.Timedelta(days=6):t0].isna().any():
            continue
        hist0 = raw.loc[t0 - pd.Timedelta(days=5):t0].to_numpy()
        lev, _ = route(rule, float(obs[t0]), days.dayofyear.to_numpy(), raw.loc[days].to_numpy(), hist0, out_resid(rule, c["lake"], t0, float(obs[t0]), list(hist0)))
        lev = obs[t0] + rule.get("alpha", 1.0) * (lev - obs[t0])
        for k in range(5):
            rows.append(dict(lake=c["lake"], lead=k + 1, err_route=lev[k] - obs[days[k]], err_persist=obs[t0] - obs[days[k]]))
    d = pd.DataFrame(rows)
    if raw_rows:
        return d
    return d.groupby(["lake", "lead"]).agg(rmse_routing_m=("err_route", lambda x: float(np.sqrt((x ** 2).mean()))), rmse_persistence_m=("err_persist", lambda x: float(np.sqrt((x ** 2).mean()))), n=("lead", "size")).reset_index()


# ---------------------------------------------------------------- the other major lakes (generic configuration)
# lake -> (BAFU level stations, area in m2 as in lake_balance_all.py); inflow gauges = maximal gauged station catchments inside the lake catchment
# (data/Level1/catchments/lake_catchments.csv); target outflow = observed outflow, or the one reconstructed by the balance where none is measured.
GENERIC = {"Zürichsee": [2209], "Thunersee": [2093], "Brienzersee": [2023], "Lac de Neuchâtel": [2642, 2154], "Murtensee": [2004],
           "Walensee": [2118], "Zugersee": [2017], "Lago di Lugano": [2021, 2101], "Lago Maggiore": [2022, 2074], "Bielersee": [2208]}
# Lake Biel receives the outflow of Lake Neuchatel (Zihl canal, routed here member by member) and the gauged Aare (Hagneck) and Suze: no rescaling of the gauges
EXTRA = {"Bielersee": ("Lac de Neuchâtel", ["2085", "2307"])}
LAKE_BAL = None


def generic_config(name, forecast_stations):
    global LAKE_BAL
    cl = pd.read_csv(H.ROOT / "data/Level1/catchments/lake_catchments.csv").set_index("lake")
    if LAKE_BAL is None:
        LAKE_BAL = pd.read_csv(H.ROOT / "data/Level2/lake_balance_daily.csv", parse_dates=["date"])
    r = cl.loc[name]; inflow = [x for x in str(r.stations).split(";") if x and x != "nan" and x in forecast_stations]
    if name in EXTRA:
        inflow = [x for x in EXTRA[name][1] if x in forecast_stations]
    return dict(lake=name, inflow=inflow, area=float(r.lake_km2) * 1e6, levels=GENERIC[name], missing=[x for x in str(r.stations).split(";") if x and x != "nan" and x not in forecast_stations])


def extra_hist(c):
    """Daily outflow of the upstream lake (observed, else reconstructed by the balance) for a lake that receives it (Biel), or None."""
    if c["lake"] not in EXTRA:
        return None
    global LAKE_BAL
    if LAKE_BAL is None:
        LAKE_BAL = pd.read_csv(H.ROOT / "data/Level2/lake_balance_daily.csv", parse_dates=["date"])
    d = LAKE_BAL[LAKE_BAL.lake == EXTRA[c["lake"]][0]].set_index("date")
    return d.qout_obs.where(d.qout_obs.notna(), d.qout_reconstructed).reindex(H.dates).ffill(limit=14)


def generic_rule(c):
    """As hybrid_basins.fit_rule: outflow = f(level, season, inflow, 7-day inflow), constrained least squares on the training days; the target is the
    observed or reconstructed outflow of lake_balance_daily.csv. Returns the rule and the full level record (m)."""
    d = LAKE_BAL[LAKE_BAL.lake == c["lake"]].set_index("date"); qo = (d.qout_obs.where(d.qout_obs.notna(), d.qout_reconstructed)).reindex(H.dates)
    h = pd.concat([H.read_station(str(s), "W").rename(str(s)) for s in c["levels"]], axis=1).mean(axis=1); hh = h.reindex(H.dates)
    q = {s: H.read_station(s, "Q").reindex(H.dates) for s in c["inflow"]}; ok = H.training_days()
    qin = sum(q.values())
    xh = extra_hist(c)
    if xh is not None:
        qin = qin + xh
    else:
        qin = qin * (qo[ok].mean() / qin[ok].mean())
    q7 = qin.rolling(7, min_periods=7).mean()
    m = ok & hh.notna().to_numpy() & qo.notna().to_numpy() & qin.notna().to_numpy() & q7.notna().to_numpy()
    h0 = float(hh[m].mean()); lower = np.r_[np.full(5, -np.inf), 0.0, 0.0, 0.0, 0.0]
    coef = B.lsq_linear(E.rule_features(hh[m].to_numpy() - h0, H.dates[m].dayofyear.to_numpy(), qin[m].to_numpy(), q7[m].to_numpy()), qo[m].to_numpy(), bounds=(lower, np.full(E.NCOEF, np.inf))).x
    return dict(h0=h0, coef=coef, area=c["area"], level=hh, proxy=qin), h.dropna()


def main(run="2026122300"):
    OUTD.mkdir(parents=True, exist_ok=True)
    fc = pd.read_csv(OUTD / f"forecast_{run}.csv", dtype={"station": str}, parse_dates=["date"])
    day0 = fc.date.min(); res, sk = [], []
    mem = pd.read_csv(OUTD / f"forecast_members_{run}.csv", dtype={"station": str}, parse_dates=["date"]); fst = set(mem.station)
    items = []
    for name in ("reuss", "rhone"):
        c = B.setup(name); items.append((c, B.fit_rule(c), H.read_station(c["level"], "W").dropna()))
    for name in GENERIC:
        c = generic_config(name, fst); rule, lv = generic_rule(c); items.append((c, rule, lv))
        if c["missing"]:
            print(name, "inflow gauges without forecast:", c["missing"])
    nrow = (len(items) + 3) // 4
    fig, axs = plt.subplots(nrow, 4, figsize=(16, 3.2 * nrow), constrained_layout=True); ax = list(axs.flat)
    for a, (c, rule, lvl) in zip(ax, items):
        ok = H.training_days(); raw = sum(H.read_station(s, "Q").reindex(H.dates) for s in c["inflow"])
        scale = 1.0 if c["lake"] in EXTRA else float(rule["proxy"][ok].mean() / raw[ok].mean())
        if REFIT or c["lake"] not in RHO_CACHE:   # decay of the outflow correction chosen on 2020-2023 (4-day level error), reported on 2024-2026; kept in lake_rho.csv
            best = None
            for rho in (0.0, 0.5, 0.7, 0.9, 1.0):
                rule["rho"] = rho; d = skill(c, rule, scale, "2020-01-01", "2023-12-25"); e = float(d[d.lead.isin([3, 4, 5])].rmse_routing_m.mean())
                if best is None or e < best[0]:
                    best = (e, rho)
            RHO_CACHE[c["lake"]] = best[1]
            r_ = skill(c, rule | {"rho": best[1], "alpha": 1.0}, scale, "2020-01-01", "2023-12-25", raw_rows=True); dd = r_.err_route - r_.err_persist; tt = -r_.err_persist   # routed change and observed change from the start level
            ALPHA_CACHE[c["lake"]] = float(np.clip((dd * tt).sum() / (dd * dd).sum(), 0.0, 1.0)); rule["alpha"] = ALPHA_CACHE[c["lake"]]
            sk.append(skill(c, rule | {"rho": best[1]}, scale))
        rule["rho"] = RHO_CACHE[c["lake"]]; rule["alpha"] = ALPHA_CACHE.get(c["lake"], 1.0); print(c["lake"], "decay of the outflow correction:", rule["rho"], " shrinkage towards persistence:", round(rule["alpha"], 2))
        t0 = lvl.index[lvl.index < day0][-1]   # full record, also the days after the end of the model forcing
        raw_full = sum(H.read_station(s, "Q") for s in c["inflow"])
        # members: the forecast file holds the ensemble quantiles of the corrected flows; paths are routed for control, p10, p50, p90 (the sum of
        # quantiles is not the quantile of the sum: p10 and p90 here are the extreme flow scenarios, a wider band than the ensemble)
        days = pd.DatetimeIndex(sorted(fc.date.unique())); xh = extra_hist(c)
        hist = (raw_full.loc[t0 - pd.Timedelta(days=5):t0] * scale + (0 if xh is None else xh.reindex(xh.index.union(raw_full.index)).ffill().loc[t0 - pd.Timedelta(days=5):t0])).to_numpy()
        resid0 = out_resid(rule, c["lake"], t0, float(lvl[t0]), list(hist)); print(c["lake"], "outflow correction at start: %+.1f m3/s" % resid0)
        lev_m, out_m, in_m = [], [], []
        for m, g in mem.groupby("member"):   # one path per ICON member (member 0 = control)
            f = sum(g[g.station == s].set_index("date").q for s in c["inflow"]).reindex(days) * scale
            if xh is not None:   # outflow of the upstream lake routed for the same member
                f = f + pd.Series(OUTS[EXTRA[c["lake"]][0]][int(m)], index=days)
            lev, out = route(rule, float(lvl[t0]), days.dayofyear.to_numpy(), f.to_numpy(), hist, resid0); lev = lvl[t0] + rule["alpha"] * (lev - lvl[t0]); lev_m.append(lev); out_m.append(out); in_m.append(f.to_numpy())
        lev_m, out_m, in_m = map(np.array, (lev_m, out_m, in_m)); OUTS[c["lake"]] = out_m; lev_rule = lev_m.copy()
        bst = None if "--rule" in sys.argv else learned_model(c["lake"])
        if bst is not None:   # level from the learned level change (better than the fitted rule at 3-5 days in 2015-2026 for all lakes, lake_learning_scores_noq.csv); the rule path stays in level_rule_m
            lev_m = np.array([learned_levels(bst, lvl, t0, days, in_m[i], hist) for i in range(len(in_m))])
        paths = {"ctrl": (lev_m[0], out_m[0], in_m[0])}; paths_r = {"ctrl": lev_rule[0]}
        for nm, q in (("p10", 10), ("p50", 50), ("p90", 90), ("max", 100)):
            paths[nm] = tuple(np.percentile(x, q, axis=0) for x in (lev_m, out_m, in_m)); paths_r[nm] = np.percentile(lev_rule, q, axis=0)
        for col, (lev, out, f) in paths.items():
            for d, l, lr, o, q in zip(days, lev, paths_r[col], out, f):
                res.append(dict(lake=c["lake"], scenario=col, date=d.date(), inflow_m3s=q, outflow_m3s=o, level_m=l, level_rule_m=lr, last_observed=t0.date(), last_level_m=float(lvl[t0])))
        o = lvl[lvl.index >= "2026-11-20"]; a.plot(o.index, o, "k", lw=1.2, label="observed level")
        a.fill_between(days, paths["p10"][0], paths["p90"][0], color="#c0392b", alpha=0.25, label="ICON members, 10-90 %"); a.plot(days, paths["p50"][0], color="#c0392b", lw=1.4, label="median of members")
        a.axvline(day0, color="gray", ls=":"); a.set_ylabel(f"{c['lake']} level (m)", fontsize=8); a.tick_params(labelsize=7); print(c["lake"], "last observed", t0.date(), "%.3f m" % lvl[t0], "-> %.3f m at %s (median of members)" % (paths["p50"][0][-1], days[-1].date()))
    ax[0].legend(frameon=False, fontsize=7)
    for a in ax[len(items):]:
        a.axis("off")
    fig.savefig(H.ROOT / f"figures/forecast_lakes_{run}.png", dpi=130); plt.close(fig)
    pd.DataFrame(res).to_csv(OUTD / f"lakes_{run}.csv", index=False, float_format="%.3f")
    if sk:
        s = pd.concat(sk)
        if (OUTD / "lake_skill.csv").exists():   # keep the lakes that were not refitted in this run
            old = pd.read_csv(OUTD / "lake_skill.csv"); s = pd.concat([old[~old.lake.isin(s.lake.unique())], s], ignore_index=True)
        s.to_csv(OUTD / "lake_skill.csv", index=False, float_format="%.4f"); print(s.round(3).to_string(index=False))
        pd.DataFrame([(k, v, ALPHA_CACHE.get(k, 1.0)) for k, v in sorted(RHO_CACHE.items())], columns=["lake", "rho", "alpha"]).to_csv(RHO_FILE, index=False)


if __name__ == "__main__":
    main(*[a for a in sys.argv[1:] if not a.startswith("--")][:1])
