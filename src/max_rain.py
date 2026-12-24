"""Maximum rain a catchment can receive before the BAFU flood danger levels 2, 3 or 4 are reached.

Method. The regional discharge model (LightGBM, features V8, trained on the 140 stations with a valid model, 2000-2025, as in forecast_chain.py) is driven by the
observed weather of an initial situation (the 15th of every month of 9 years: 2001, 2004, ..., 2025, so 108 situations that cover wet, dry, snowy and warm
states) plus a synthetic rain event: R mm over the catchment, spread evenly over D days (D = 1, 2, 3, 5 days, i.e. 24 h to 120 h, the ICON-CH2 horizon),
starting on that day. The peak daily discharge within D + 4 days is kept. R is scanned over 10 values (10 to 350 mm). The smallest R that reaches a threshold
(linear interpolation between scanned values) is the admissible rain of that situation.
Thresholds. wl_1, wl_2, wl_3 of the BAFU station list start danger levels 2, 3, 4 (instantaneous discharge). The model gives daily means of natural flow
and underestimates peaks, so each threshold is scaled to the model: thr_model = wl * (median annual maximum of the model, 2000-2025) / HQ2 (BAFU flood
statistics). A catchment that reaches HQ2 in the model reaches the lowest threshold, whatever the daily-mean bias. Stations without BAFU HQ2 are not scaled.
Limits. Natural flow (no lakes, dams, diversions); trees do not extrapolate beyond the discharge seen in training (a threshold that is never reached is
reported as "not reached below 350 mm"); the event is evenly spread, a real storm is peakier; the model was not trained on synthetic rain.

Run from the project root (about 40 min on 4 cores): python src/max_rain.py run     then     python src/max_rain.py summary
Outputs (data/Level2/max_rain/): scenario_peaks.csv (every scenario), thresholds_model.csv, admissible_rain.csv (station, month, duration, level: R of
every situation summarised), risk_ranking.csv; figures/max_rain_*.png
"""
import json
import re
import sys
import warnings
from multiprocessing import get_context
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hybrid_aare as H  # noqa: E402
import hybrid_aare_eval as E  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = H.ROOT
OUT = ROOT / "data/Level2/max_rain"
YEARS = [2001, 2004, 2007, 2010, 2013, 2016, 2019, 2022, 2025]
DURATIONS = [1, 2, 3, 5]
AMOUNTS = [0, 10, 20, 35, 55, 80, 110, 150, 200, 270, 350]   # mm added over the catchment; 0 = the observed weather alone
SPIN = 400   # days of weather before the event (the features reach back 365 days)
FEATS, PARAMS = H.EXP["V8"]
ST = [s for s in H.X.station.unique() if s in H.rain.columns and s in H.D.index]
MODEL = None


def train():
    d = H.X[H.X.Q.notna() & H.X.station.isin(ST) & (H.X.date.dt.year <= 2025) & (H.X.date.dt.year >= 2000) & (H.X.date.dt.dayofyear % H.STRIDE == 0)]
    return lgb.LGBMRegressor(**PARAMS).fit(d[FEATS], d["y"])


def simulate(rain, temp):
    """Daily discharge (m3/s), DataFrame date x station, for the weather of a window; the module state of hybrid_aare is replaced in this process."""
    H.rain, H.temp, H.dates = rain, temp, rain.index
    f = E.features(ST)
    q = np.clip(MODEL.predict(f[FEATS]), 0, None) ** 2 * f.area_km2 / 86.4
    return f.assign(q=q).pivot(index="date", columns="station", values="q").reindex(columns=ST)


RAIN, TEMP = H.rain[ST].astype(float).copy(), H.temp[ST].astype(float).copy()


def _init():
    global MODEL
    MODEL = lgb.Booster(model_file=str(ROOT / "data/Level2/models/q_v8_all_stations.txt"))


def scenario(task):
    year, month, dur, amount = task
    t0 = pd.Timestamp(year, month, 15); idx = RAIN.index[(RAIN.index >= t0 - pd.Timedelta(days=SPIN)) & (RAIN.index <= t0 + pd.Timedelta(days=dur + 4))]
    r = RAIN.loc[idx].copy()
    if amount:
        r.loc[t0:t0 + pd.Timedelta(days=dur - 1)] += amount / dur
    q = simulate(r, TEMP.loc[idx].copy()).loc[t0:t0 + pd.Timedelta(days=dur + 4)]
    return task, q.max().to_numpy()


def run():
    global MODEL
    OUT.mkdir(parents=True, exist_ok=True)
    MODEL = train(); MODEL.booster_.save_model(str(ROOT / "data/Level2/models/q_v8_all_stations.txt")); print("model trained,", len(ST), "stations", flush=True)
    tasks = [(y, m, 1, 0) for y in YEARS for m in range(1, 13)] + [(y, m, d, a) for y in YEARS for m in range(1, 13) for d in DURATIONS for a in AMOUNTS[1:]]
    rows = []
    with get_context("spawn").Pool(4, initializer=_init) as p:   # spawn: forked workers hang after LightGBM has used OpenMP in the parent
        for i, (task, pk) in enumerate(p.imap_unordered(scenario, tasks, chunksize=4)):
            y, m, d, a = task
            rows.append(pd.DataFrame(dict(station=ST, year=y, month=m, duration=d, amount_mm=a, peak_m3s=pk)))
            if i % 200 == 0:
                print(i, "of", len(tasks), flush=True)
    r = pd.concat(rows, ignore_index=True)
    base = r[r.amount_mm == 0].drop(columns="duration")
    r = pd.concat([r[r.amount_mm > 0], pd.concat([base.assign(duration=d) for d in DURATIONS])], ignore_index=True)   # the observed weather alone is the R = 0 point of every duration
    r.to_csv(OUT / "scenario_peaks.csv", index=False, float_format="%.3f")


def history_maxima():
    """Median annual maximum (daily mean) of the model on the observed weather 2000-2025, per station."""
    q = simulate(RAIN.copy(), TEMP.copy()); q = q[(q.index >= "2000-01-01") & (q.index <= "2025-12-31")]
    return q.groupby(q.index.year).max().median()


def raw_thresholds():
    """wl_1, wl_2, wl_3 of the BAFU station list (m3/s), start of danger levels 2, 3, 4; stations with a level in m a.s.l. have none."""
    rows = []
    for f in json.load(open(ROOT / "data/Level0/bafu/hydro_sensor_pq.geojson"))["features"]:
        p = f["properties"]
        if p["kind"] != "river":
            continue
        r = dict(station=p["key"])
        for k, lev in (("wl_1", 2), ("wl_2", 3), ("wl_3", 4)):
            m = re.match(r"\s*([-\d.]+)\s*(.*)", p.get(k) or "")
            r[f"level{lev}"] = (float(m.group(1)) / (1000.0 if m.group(2).startswith("l/s") else 1.0)) if m and ("m³/s" in m.group(2) or m.group(2).startswith("l/s")) else np.nan
        rows.append(r)
    return pd.DataFrame(rows).set_index("station")


def thresholds(hist_max):
    t = raw_thresholds().reindex(ST); rp = pd.read_csv(ROOT / "data/Level1/return_periods.csv", dtype={"station": str})
    hq2 = rp[(rp.kind == "hq") & (rp["T"] == 2)].set_index("station").q.reindex(ST)
    scale = (hist_max / hq2).where(hq2.notna(), 1.0)   # 1 where BAFU gives no HQ2: unscaled
    out = t.mul(scale, axis=0).add_suffix("_model"); out["hq2_bafu"] = hq2; out["model_median_annual_max"] = hist_max; out["scaled"] = hq2.notna()
    return t.join(out)


def run():
    global MODEL
    OUT.mkdir(parents=True, exist_ok=True)
    MODEL = train(); MODEL.booster_.save_model(str(ROOT / "data/Level2/models/q_v8_all_stations.txt")); print("model trained,", len(ST), "stations", flush=True)
    thresholds(history_maxima()).to_csv(OUT / "thresholds_model.csv", float_format="%.3f"); print("history done", flush=True)
    tasks = [(y, m, 1, 0) for y in YEARS for m in range(1, 13)] + [(y, m, d, a) for y in YEARS for m in range(1, 13) for d in DURATIONS for a in AMOUNTS[1:]]
    rows = []
    with get_context("spawn").Pool(4, initializer=_init) as p:   # spawn: forked workers hang after LightGBM has used OpenMP in the parent
        for i, (task, pk) in enumerate(p.imap_unordered(scenario, tasks, chunksize=4)):
            y, m, d, a = task
            rows.append(pd.DataFrame(dict(station=ST, year=y, month=m, duration=d, amount_mm=a, peak_m3s=pk)))
            if i % 200 == 0:
                print(i, "of", len(tasks), flush=True)
    r = pd.concat(rows, ignore_index=True)
    base = r[r.amount_mm == 0].drop(columns="duration")
    r = pd.concat([r[r.amount_mm > 0], pd.concat([base.assign(duration=d) for d in DURATIONS])], ignore_index=True)   # the observed weather alone is the R = 0 point of every duration
    r.to_csv(OUT / "scenario_peaks.csv", index=False, float_format="%.3f")


def admissible(peaks, thr):
    """Smallest added rain (mm) that reaches each level, per station, situation (year, month) and duration. inf: not reached below 350 mm."""
    rows = []
    for (s, y, m, d), g in peaks.groupby(["station", "year", "month", "duration"]):
        g = g.sort_values("amount_mm"); a, q = g.amount_mm.to_numpy(float), np.maximum.accumulate(g.peak_m3s.to_numpy())
        for lev in (2, 3, 4):
            th = thr.loc[s, f"level{lev}_model"] if s in thr.index else np.nan
            if np.isnan(th):
                continue
            r = 0.0 if q[0] >= th else (np.inf if q[-1] < th else float(np.interp(th, q, a)))
            rows.append((s, y, m, d, lev, r))
    return pd.DataFrame(rows, columns=["station", "year", "month", "duration", "level", "rain_mm"])


def summary():
    thr = pd.read_csv(OUT / "thresholds_model.csv", dtype={"station": str}, index_col=0)
    peaks = pd.read_csv(OUT / "scenario_peaks.csv", dtype={"station": str})
    adm = admissible(peaks, thr); adm.to_csv(OUT / "admissible_rain_by_situation.csv", index=False, float_format="%.1f")
    agg = adm.groupby(["station", "month", "duration", "level"]).rain_mm.agg(
        r_min="min", r_p10=lambda x: x.quantile(0.1), r_median="median", share_reached=lambda x: float(np.isfinite(x).mean()), share_already=lambda x: float((x == 0).mean())).reset_index()
    agg.to_csv(OUT / "admissible_rain.csv", index=False, float_format="%.2f")
    # observed rain of the same durations: largest and 99th percentile of the D-day total (days that end in the month), all years
    clim = []
    for s in ST:
        r = H.rain[s].astype(float)
        for d in DURATIONS:
            x = r.rolling(d).sum().dropna(); x = x[(x.index >= "2000-01-01") & (x.index <= "2025-12-31")]
            clim.append(dict(station=s, duration=d, rain_p99_mm=x.quantile(0.99), rain_max_mm=x.max()))
    clim = pd.DataFrame(clim); clim.to_csv(OUT / "observed_rain_extremes.csv", index=False, float_format="%.1f")
    # risk ranking: lowest admissible rain over the year (p10 of the situations), relative to the largest observed rain of the same duration
    rk = agg[(agg.duration == 2) & (agg.level == 3)].merge(clim[clim.duration == 2], on=["station", "duration"])
    rk["ratio_to_observed_max"] = rk.r_p10 / rk.rain_max_mm
    rk = rk.sort_values("ratio_to_observed_max").groupby("station").first().reset_index().sort_values("ratio_to_observed_max")
    names = {str(s["id"]): s["name"] for s in json.load(open(ROOT / "data/Level2/dashboard_v2/sites.json"))["rows"]}
    rk.insert(1, "name", rk.station.map(names)); rk.to_csv(OUT / "risk_ranking.csv", index=False, float_format="%.2f")
    print(rk.head(15)[["station", "name", "month", "r_p10", "rain_max_mm", "ratio_to_observed_max", "share_reached"]].to_string(index=False))
    figures(agg, rk)


def figures(agg, rk):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    for a, lev in zip(ax, (2, 3, 4)):
        g = agg[(agg.level == lev) & (agg.duration == 2)].replace(np.inf, np.nan)
        m = g.pivot(index="station", columns="month", values="r_p10")
        a.plot(range(1, 13), m.median(), "k", lw=2, label="median of stations"); a.fill_between(range(1, 13), m.quantile(0.1), m.quantile(0.9), color="0.8", label="10-90 % of stations")
        a.set_title(f"Danger level {lev}: 2-day rain, 10th percentile\nof the initial situations", fontsize=9); a.set_xlabel("month"); a.set_ylabel("mm"); a.set_yscale("log")
    ax[0].legend(frameon=False)
    fig.savefig(ROOT / "figures/max_rain_by_month.png", dpi=130); plt.close(fig)
    fig, a = plt.subplots(figsize=(8, 5), constrained_layout=True)
    top = rk.head(25).iloc[::-1]; a.barh(top.name.str.slice(0, 38), top.ratio_to_observed_max, color="#c0392b")
    a.axvline(1, color="k", ls=":"); a.set_xlabel("admissible 2-day rain for level 3 (10th percentile of the situations) / largest observed 2-day rain 2000-2025")
    a.set_title("The 25 catchments closest to danger level 3"); fig.savefig(ROOT / "figures/max_rain_ranking.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    {"run": run, "summary": summary}[sys.argv[1]]()
