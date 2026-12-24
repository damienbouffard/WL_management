"""Quality of the models at every station: scores per period and model, references, errors by season and regime, flood detection.

Variables and models
  Q   discharge        regional LightGBM (spatial cross-validation 1999-2026: the station is never in the training set), same with the local calibration
                       (model B: seasonal log-ridge fitted on 1999-2023, so 2024-2026 is a true holdout), and two references: day-of-year climatology and
                       persistence (value of the day before).
  WT  water temperature national LightGBM (spatial cross-validation), same with the local calibration, references climatology and persistence.
Periods  development 1999-2023 (used to choose and tune the models and the calibration) and test 2024-2026 (the same for every model, never used for tuning);
         "all" 1999-2026.
Scores   Q: KGE (r, alpha = sd ratio, beta = mean ratio), NSE, NSE of log Q, bias %, RMSE; WT: RMSE, MAE, bias; both: skill against the climatology
         (1 - MSE / MSE of the climatology; the climatology of a development year is computed without that year).
Regimes  seasons (DJF, MAM, JJA, SON): bias % (Q) or bias and RMSE (WT); Q: low flows (observed below the station's 10th percentile) and high flows (above
         the 90th and 99th percentile): bias % and RMSE %; WT: heat (observed above the station's 95th percentile in June to September): bias and RMSE.
Floods   BAFU danger levels 2, 3, 4 (wl_1, wl_2, wl_3 of the station list, instantaneous discharge). Daily means are lower than instantaneous peaks and the model
         is lower again, so every threshold is expressed as a multiple of the 2-year flood: the daily-mean level for the observations is
         wl * median annual maximum of the observed daily means / HQ2 (BAFU), for the model wl * median annual maximum of the model / HQ2 (development years).
         Episode = days above the level separated by less than 5 days. Hit: the model exceeds its level within +-2 days of the observed episode. False
         alarm: a model episode with no observed episode within +-2 days. Peak error: model maximum within +-2 days over observed maximum. Timing: day of the
         model maximum minus day of the observed maximum.
Run from the project root: python src/station_quality.py
Outputs: data/Level2/quality/station_scores.csv, station_regimes.csv, station_floods.csv, station_best.csv, summary_*.csv, data/Level2/dashboard_v2/quality.json
"""
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/Level2/quality"
DEV = ("1999-01-01", "2023-12-31")
TEST = ("2024-01-01", "2026-12-31")
PERIODS = {"development": DEV, "test": TEST, "all": ("1999-01-01", "2026-12-31")}
SEASONS = {"DJF": (12, 1, 2), "MAM": (3, 4, 5), "JJA": (6, 7, 8), "SON": (9, 10, 11)}


# ---------------------------------------------------------------- references
def climatology(s, dev_years):
    """Day-of-year mean of the development years, smoothed over 15 days (circular); returns a function (date index) -> values. Development years: leave-one-year-out."""
    x = s[(s.index.year.isin(dev_years))]
    m = x.groupby([x.index.year, np.minimum(x.index.dayofyear, 365)]).mean().unstack()   # year x doy
    m = m.reindex(columns=range(1, 366))

    def smooth(a):   # circular 15-day mean ignoring NaN
        pad = np.concatenate([a[:, -7:], a, a[:, :7]], axis=1); k = np.ones(15)
        num = np.apply_along_axis(lambda r: np.convolve(np.nan_to_num(r), k, "valid"), 1, pad); den = np.apply_along_axis(lambda r: np.convolve(~np.isnan(r), k, "valid"), 1, pad)
        return np.where(den > 0, num / np.maximum(den, 1), np.nan)
    arr = m.to_numpy(float); tot = np.where(np.isnan(arr), 0, arr).sum(0); cnt = (~np.isnan(arr)).sum(0)
    full = smooth(np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)[None])[0]
    loo = {y: smooth(np.where(cnt - (~np.isnan(arr[i])) > 0, (tot - np.nan_to_num(arr[i])) / np.maximum(cnt - (~np.isnan(arr[i])), 1), np.nan)[None])[0] for i, y in enumerate(m.index)}

    def f(idx):
        d = np.minimum(idx.dayofyear.to_numpy(), 365) - 1
        out = np.array([(loo.get(y, full))[k] for y, k in zip(idx.year, d)])
        return out
    return f


# ---------------------------------------------------------------- metrics
def kge_parts(o, m):
    r = np.corrcoef(o, m)[0, 1]; a = m.std() / o.std(); b = m.mean() / o.mean()
    return 1 - np.sqrt((r - 1) ** 2 + (a - 1) ** 2 + (b - 1) ** 2), r, a, b


def q_scores(o, m, clim):
    k, r, a, b = kge_parts(o, m); e = m - o
    nse = 1 - (e ** 2).sum() / ((o - o.mean()) ** 2).sum(); eps = 0.01 * o.mean()
    lo, lm = np.log(o + eps), np.log(m + eps)
    out = dict(n=len(o), KGE=k, r=r, alpha=a, beta=b, NSE=nse, NSE_log=1 - ((lm - lo) ** 2).sum() / ((lo - lo.mean()) ** 2).sum(), bias_pct=100 * (b - 1), RMSE=np.sqrt((e ** 2).mean()))
    if clim is not None:
        out["skill_vs_clim"] = 1 - (e ** 2).sum() / ((clim - o) ** 2).sum()
    return out


def wt_scores(o, m, clim):
    e = m - o; out = dict(n=len(o), RMSE=np.sqrt((e ** 2).mean()), MAE=np.abs(e).mean(), bias=e.mean(), r=np.corrcoef(o, m)[0, 1], NSE=1 - (e ** 2).sum() / ((o - o.mean()) ** 2).sum())
    if clim is not None:
        out["skill_vs_clim"] = 1 - (e ** 2).sum() / ((clim - o) ** 2).sum()
    return out


def scores_table(var, d, models, fn):
    """d: DataFrame station, date, obs, <models>, clim, pers. Returns one row per station, model, period."""
    rows = []
    for s, g in d.groupby("station"):
        g = g.set_index("date").sort_index()
        for per, (a, b) in PERIODS.items():
            x = g.loc[a:b].dropna(subset=["obs"])
            if len(x) < 365:
                continue
            for mod in models:
                y = x.dropna(subset=[mod, "clim"])
                if len(y) < 365:
                    continue
                rows.append(dict(station=s, variable=var, model=mod, period=per, **fn(y.obs.to_numpy(float), y[mod].to_numpy(float), y.clim.to_numpy(float))))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- regimes
def regimes_q(d, models):
    rows = []
    for s, g in d.groupby("station"):
        g = g.set_index("date").sort_index(); dev = g.loc[DEV[0]:DEV[1], "obs"].dropna()
        if len(dev) < 365:
            continue
        p10, p90, p99 = dev.quantile([0.1, 0.9, 0.99]); x = g.dropna(subset=["obs"])   # all years: the regimes use the thresholds of the development years
        for mod in models:
            y = x.dropna(subset=[mod])
            masks = {f"season_{k}": y.index.month.isin(v) for k, v in SEASONS.items()}
            masks |= {"low_flow(<P10)": y.obs <= p10, "high_flow(>P90)": y.obs >= p90, "flood(>P99)": y.obs >= p99}
            for k, mk in masks.items():
                z = y[np.asarray(mk)]
                if len(z) < 20:
                    continue
                rows.append(dict(station=s, variable="Q", model=mod, regime=k, n=len(z), bias_pct=100 * (z[mod].mean() / z.obs.mean() - 1), rmse_pct=100 * np.sqrt(((z[mod] - z.obs) ** 2).mean()) / z.obs.mean()))
    return pd.DataFrame(rows)


def regimes_wt(d, models):
    rows = []
    for s, g in d.groupby("station"):
        g = g.set_index("date").sort_index(); y0 = g.dropna(subset=["obs"])
        if len(y0) < 365:
            continue
        p95 = y0.obs.quantile(0.95)
        for mod in models:
            y = y0.dropna(subset=[mod]); e = y[mod] - y.obs
            masks = {f"season_{k}": y.index.month.isin(v) for k, v in SEASONS.items()}
            masks["heat(>P95, Jun-Sep)"] = (y.obs >= p95) & y.index.month.isin([6, 7, 8, 9])
            for k, mk in masks.items():
                z = e[np.asarray(mk)]
                if len(z) < 20:
                    continue
                rows.append(dict(station=s, variable="WT", model=mod, regime=k, n=len(z), bias=z.mean(), rmse=np.sqrt((z ** 2).mean())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- floods
def episodes(flag, gap=5):
    """Index ranges (start, end) of runs of True separated by less than `gap` days."""
    i = np.flatnonzero(flag)
    if len(i) == 0:
        return []
    cuts = np.flatnonzero(np.diff(i) >= gap); starts = np.r_[i[0], i[cuts + 1]]; ends = np.r_[i[cuts], i[-1]]
    return list(zip(starts, ends))


def raw_thresholds():
    t = {}
    for f in json.load(open(ROOT / "data/Level0/bafu/hydro_sensor_pq.geojson"))["features"]:
        p = f["properties"]
        if p["kind"] != "river":
            continue
        v = []
        for k in ("wl_1", "wl_2", "wl_3"):
            m = re.match(r"\s*([-\d.]+)\s*(.*)", p.get(k) or "")
            v.append(float(m.group(1)) / (1000.0 if m.group(2).startswith("l/s") else 1.0) if m and ("m³/s" in m.group(2) or m.group(2).startswith("l/s")) else np.nan)
        t[p["key"]] = v
    return t


def floods(d, models):
    thr = raw_thresholds(); rp = pd.read_csv(ROOT / "data/Level1/return_periods.csv", dtype={"station": str}); hq2 = rp[(rp.kind == "hq") & (rp["T"] == 2)].set_index("station").q
    rows = []
    for s, g in d.groupby("station"):
        if s not in thr or s not in hq2.index or np.isnan(thr[s][0]):
            continue
        g = g.set_index("date").sort_index(); dev = g.loc[DEV[0]:DEV[1]]
        am_o = dev.obs.groupby(dev.index.year).max().median()
        for mod in models:
            am_m = dev[mod].groupby(dev.index.year).max().median()
            if not (am_o > 0 and am_m > 0):
                continue
            y = g.dropna(subset=["obs", mod]); idx = y.index
            for per, (a, b) in (("all", PERIODS["all"]), ("test", TEST)):
                z = y.loc[a:b]
                if len(z) < 300:
                    continue
                o, m = z.obs.to_numpy(), z[mod].to_numpy()
                for lev, w in zip((2, 3, 4), thr[s]):
                    if np.isnan(w):
                        continue
                    to, tm = w * am_o / hq2[s], w * am_m / hq2[s]
                    eo, em = episodes(o >= to), episodes(m >= tm)
                    hits, perr, terr = 0, [], []
                    for (a0, a1) in eo:
                        lo, hi = max(a0 - 2, 0), min(a1 + 3, len(o))
                        if m[lo:hi].max() >= tm:
                            hits += 1
                        pk_o = a0 + int(np.argmax(o[a0:a1 + 1])); lo2, hi2 = max(pk_o - 3, 0), min(pk_o + 4, len(o))
                        perr.append(100 * (m[lo2:hi2].max() / o[pk_o] - 1)); terr.append(lo2 + int(np.argmax(m[lo2:hi2])) - pk_o)
                    fa = sum(1 for (b0, b1) in em if not any(b0 - 2 <= a1 and a0 - 2 <= b1 for (a0, a1) in eo))
                    rows.append(dict(station=s, model=mod, period=per, level=lev, thr_obs_m3s=to, thr_model_m3s=tm, n_events_obs=len(eo), hits=hits, n_events_model=len(em), false_alarms=fa,
                                     POD=hits / len(eo) if eo else np.nan, FAR=fa / len(em) if em else np.nan, peak_err_pct_median=float(np.median(perr)) if perr else np.nan,
                                     timing_days_median=float(np.median(terr)) if terr else np.nan))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- data
def build_q():
    d = pd.read_csv(ROOT / "data/Level2/q_v5/cv_predictions.csv", dtype={"station": str}, parse_dates=["date"]).rename(columns={"Q": "obs", "pred": "regional", "cal": "calibrated"})
    return add_refs(d, ["regional", "calibrated"])


def build_wt():
    d = pd.read_csv(ROOT / "data/Level2/wt_v3/cv_predictions.csv", dtype={"station": str}, parse_dates=["date"]).rename(columns={"WT": "obs", "WT_cv": "regional", "WT_cal": "calibrated"})
    return add_refs(d, ["regional", "calibrated"])


def add_refs(d, models):
    parts = []
    for s, g in d.groupby("station"):
        g = g.sort_values("date").set_index("date"); full = g.reindex(pd.date_range(g.index.min(), g.index.max()))
        f = climatology(full.obs, range(1999, 2024))
        full["clim"] = f(full.index); full["persistence"] = full.obs.shift(1); full["station"] = s
        parts.append(full.dropna(subset=["obs"]).reset_index(names="date")[["station", "date", "obs", *models, "clim", "persistence"]])
    out = pd.concat(parts, ignore_index=True)
    out["climatology"] = out["clim"]
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    q, w = build_q(), build_wt(); models = ["regional", "calibrated", "climatology", "persistence"]
    sc = pd.concat([scores_table("Q", q, models, q_scores), scores_table("WT", w, models, wt_scores)], ignore_index=True)
    sc.to_csv(OUT / "station_scores.csv", index=False, float_format="%.4f")
    rg = pd.concat([regimes_q(q, ["regional", "calibrated", "climatology"]), regimes_wt(w, ["regional", "calibrated", "climatology"])], ignore_index=True)
    rg.to_csv(OUT / "station_regimes.csv", index=False, float_format="%.3f")
    fl = floods(q, ["regional", "calibrated"]); fl.to_csv(OUT / "station_floods.csv", index=False, float_format="%.3f")
    print(len(sc), "score rows,", len(rg), "regime rows,", len(fl), "flood rows")
    # best model per variable, test period: Q by KGE, WT by RMSE (the references are not candidates)
    t = sc[(sc.period == "test") & sc.model.isin(["regional", "calibrated"])]
    best = pd.concat([t[t.variable == "Q"].sort_values("KGE", ascending=False).groupby("station").first().reset_index()[["station", "variable", "model", "KGE"]].rename(columns={"KGE": "value"}).assign(criterion="KGE"),
                      t[t.variable == "WT"].sort_values("RMSE").groupby("station").first().reset_index()[["station", "variable", "model", "RMSE"]].rename(columns={"RMSE": "value"}).assign(criterion="RMSE")])
    best.to_csv(OUT / "station_best.csv", index=False, float_format="%.3f")
    summaries(sc, rg, fl, best)
    to_json(sc, rg, fl, best)


def to_json(sc, rg, fl, best):
    """Compact per-station record for the dashboard (data/Level2/dashboard_v2/quality.json)."""
    def rd(v):
        return None if pd.isna(v) else round(float(v), 3)
    rows = {}
    for r in sc.itertuples():
        d = rows.setdefault(r.station, {}).setdefault(r.variable, {}).setdefault(r.model, {})
        keys = ("n", "KGE", "r", "alpha", "beta", "NSE", "NSE_log", "bias_pct", "RMSE", "skill_vs_clim") if r.variable == "Q" else ("n", "RMSE", "MAE", "bias", "r", "NSE", "skill_vs_clim")
        d[r.period] = {k: rd(getattr(r, k)) for k in keys}
    for r in rg.itertuples():
        keys = ("bias_pct", "rmse_pct") if r.variable == "Q" else ("bias", "rmse")
        rows.setdefault(r.station, {}).setdefault("reg", {}).setdefault(r.variable, {}).setdefault(r.model, {})[r.regime] = [r.n] + [rd(getattr(r, k)) for k in keys]
    for r in fl.itertuples():
        rows.setdefault(r.station, {}).setdefault("fl", {}).setdefault(r.model, {}).setdefault(r.period, {})[str(r.level)] = [r.n_events_obs, r.hits, r.n_events_model, r.false_alarms, rd(r.peak_err_pct_median), rd(r.timing_days_median), rd(r.thr_obs_m3s)]
    for r in best.itertuples():
        rows.setdefault(r.station, {}).setdefault("best", {})[r.variable] = [r.model, r.criterion, rd(r.value)]
    meta = [dict(label="Script", value="src/station_quality.py"), dict(label="Periods", value="development 1999-2023, test 2024-2026 (identical for all models)"),
            dict(label="Flood columns", value="events observed, hits, model events, false alarms, median peak error %, median timing (days), observed daily-mean level (m3/s)")]
    json.dump(dict(rows=[dict(id=k, **v) for k, v in rows.items()], meta=meta), open(ROOT / "data/Level2/dashboard_v2/quality.json", "w"), separators=(",", ":"))


def summaries(sc, rg, fl, best):
    a = sc[sc.variable == "Q"].groupby(["model", "period"])[["KGE", "r", "alpha", "beta", "NSE", "NSE_log", "bias_pct", "skill_vs_clim"]].median().round(3); a.to_csv(OUT / "summary_Q.csv")
    b = sc[sc.variable == "WT"].groupby(["model", "period"])[["RMSE", "MAE", "bias", "NSE", "skill_vs_clim"]].median().round(3); b.to_csv(OUT / "summary_WT.csv")
    c = rg.groupby(["variable", "model", "regime"])[[x for x in ("bias_pct", "rmse_pct", "bias", "rmse") if x in rg]].median().round(2); c.to_csv(OUT / "summary_regimes.csv")
    f = fl.groupby(["model", "period", "level"]).agg(n_events=("n_events_obs", "sum"), hits=("hits", "sum"), n_model=("n_events_model", "sum"), false_alarms=("false_alarms", "sum"),
                                                     peak_err_median=("peak_err_pct_median", "median"), timing_median=("timing_days_median", "median"), stations=("station", "nunique")).reset_index()
    f["POD"] = f.hits / f.n_events; f["FAR"] = f.false_alarms / f.n_model; f.round(3).to_csv(OUT / "summary_floods.csv", index=False)
    print(a.to_string()); print(b.to_string()); print(f.round(2).to_string(index=False)); print(best.groupby(["variable", "model"]).size())


if __name__ == "__main__":
    main()
