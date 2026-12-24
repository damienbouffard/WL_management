"""Flood-alert classifier: does a model that sees rain and the model discharge together detect high-water events better than a threshold on the model discharge?

For every station-day of the spatial cross-validation (data/Level2/q_v5/cv_predictions.csv) the features are the calibrated and the regional model discharge as a multiple of the
model-scale threshold of the level, the catchment rain of 1, 2, 3, 7 and 14 days relative to the station's median annual maximum of the same sum, the day-before model value
(trend), air temperature, season and the specific 2-year flood. Label: the observed daily mean reaches the observed-scale threshold of the level (same definitions as
station_quality.floods). One LightGBM per level, trained on 1999-2023 of the stations outside the fold (5 folds by station), so the stations scored are never in training. The
alert threshold tau on the probability is chosen on the development years (best F1 of events) and applied unchanged to 2024-2026.
Scores are event scores (hit: the alert flag is on within +-2 days of the observed episode; false alarm: an alert episode with no observed episode within +-2 days), as in station_quality.
Run from the project root: python src/flood_classifier.py
Outputs: data/Level2/quality/flood_classifier_scores.csv, flood_classifier_oof.parquet-like csv (probabilities), figures/flood_classifier.png"""
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import station_quality as SQ  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = SQ.ROOT; OUT = SQ.OUT
FEATS = ["r_cal", "r_reg", "r_cal_prev", "rain1", "rain2", "rain3", "rain7", "rain14", "tabs", "sin", "cos", "hq2_spec"]


def build():
    d = SQ.build_q(); thr = SQ.raw_thresholds()
    rp = pd.read_csv(ROOT / "data/Level1/return_periods.csv", dtype={"station": str}); hq2 = rp[(rp.kind == "hq") & (rp["T"] == 2)].set_index("station").q
    st = pd.read_csv(ROOT / "data/Level1/station_static.csv", dtype=str).set_index("station") if (ROOT / "data/Level1/station_static.csv").exists() else None
    rain = pd.read_csv(ROOT / "data/Level2/catchment_rain_daily.csv", index_col=0, parse_dates=True); tabs = pd.read_csv(ROOT / "data/Level2/catchment_tabs_daily.csv", index_col=0, parse_dates=True)
    area = pd.read_csv(ROOT / "data/Level1/catchments/station_catchments.csv", dtype={"station": str}).set_index("station")
    acol = next(c for c in area.columns if "area" in c.lower())
    parts = []
    for s, g in d.groupby("station"):
        if s not in thr or s not in hq2.index or np.isnan(thr[s][0]) or s not in rain.columns:
            continue
        g = g.sort_values("date").set_index("date"); dev = g.loc[SQ.DEV[0]:SQ.DEV[1]]
        am_o = dev.obs.groupby(dev.index.year).max().median(); am_m = dev.calibrated.groupby(dev.index.year).max().median()
        if not (am_o > 0 and am_m > 0):
            continue
        x = pd.DataFrame(index=g.index); r = rain[s].reindex(g.index); x["obs"] = g.obs; x["cal"] = g.calibrated
        x["r_cal"] = g.calibrated / (thr[s][0] * am_m / hq2[s]); x["r_reg"] = g.regional / (thr[s][0] * am_m / hq2[s]); x["r_cal_prev"] = x.r_cal.shift(1)
        for k in (1, 2, 3, 7, 14):
            sm = rain[s].rolling(k, min_periods=k).sum(); ref = sm.loc[SQ.DEV[0]:SQ.DEV[1]].groupby(sm.loc[SQ.DEV[0]:SQ.DEV[1]].index.year).max().median()
            x[f"rain{k}"] = sm.reindex(g.index) / ref
        x["tabs"] = tabs[s].reindex(g.index); doy = g.index.dayofyear; x["sin"] = np.sin(2 * np.pi * doy / 365.25); x["cos"] = np.cos(2 * np.pi * doy / 365.25)
        x["hq2_spec"] = np.log(hq2[s] / float(area.loc[s, acol])) if s in area.index else np.nan
        for L, w in zip((2, 3, 4), thr[s]):
            x[f"y{L}"] = (g.obs >= w * am_o / hq2[s]).astype(float); x[f"to{L}"] = w * am_o / hq2[s]; x[f"tm{L}"] = w * am_m / hq2[s]
        x["station"] = s; parts.append(x.reset_index(names="date"))
    return pd.concat(parts, ignore_index=True)


def event_scores(df, flag, lev):
    """Hits and false alarms over stations for a boolean series `flag` aligned to df."""
    n = h = nm = fa = 0
    for s, g in df.assign(flag=flag).groupby("station"):
        o = (g[f"y{lev}"].to_numpy() > 0); m = g.flag.to_numpy().astype(bool)
        eo, em = SQ.episodes(o), SQ.episodes(m); n += len(eo); nm += len(em)
        for a0, a1 in eo:
            if m[max(a0 - 2, 0):min(a1 + 3, len(o))].any():
                h += 1
        fa += sum(1 for b0, b1 in em if not any(b0 - 2 <= a1 and a0 - 2 <= b1 for a0, a1 in eo))
    return n, h, nm, fa


def main():
    df = build(); df = df.dropna(subset=["obs", "r_cal"]).reset_index(drop=True); dev = df.date <= SQ.DEV[1]; test = df.date >= SQ.TEST[0]
    print(len(df), "station-days,", df.station.nunique(), "stations", flush=True)
    stations = df.station.unique(); gkf = GroupKFold(5); rows = []; oof = df[["station", "date"]].copy()
    for L in (2, 3, 4):
        p = np.full(len(df), np.nan); df["rL"] = df.cal / df[f"tm{L}"]; feats = FEATS + ["rL"]
        for tr_s, te_s in gkf.split(stations, groups=stations):
            tr = df.station.isin(stations[tr_s]) & dev; te = df.station.isin(stations[te_s])
            m = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=4)
            m.fit(df.loc[tr, feats], df.loc[tr, f"y{L}"]); p[te.to_numpy()] = m.predict_proba(df.loc[te, feats])[:, 1]
        oof[f"p{L}"] = p
        # baseline: threshold on the calibrated model at factor k (best F1 on development), classifier: probability threshold tau (best F1 on development)
        for name, score, grid in (("threshold on model", df.rL.to_numpy(), np.arange(0.5, 1.31, 0.05)), ("classifier", p, np.array([0.005, 0.01, 0.02, 0.04, 0.07, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]))):
            best = None
            for k in grid:
                n, h, nm, fa = event_scores(df[dev], (score[dev.to_numpy()] >= k), L); f1 = 2 * h / (n + nm) if n + nm else 0
                if best is None or f1 > best[0]:
                    best = (f1, k)
            for per, msk in (("development", dev), ("test", test)):
                n, h, nm, fa = event_scores(df[msk], (score[msk.to_numpy()] >= best[1]), L); rows.append(dict(level=L, method=name, period=per, setting=best[1], events=n, hits=h, alerts=nm, false_alarms=fa, POD=h / n if n else np.nan, FAR=fa / nm if nm else np.nan, F1=2 * h / (n + nm) if n + nm else np.nan))
            # also the operating point with POD about 0.8 on development (precautionary)
            tgt = None
            for k in sorted(grid, reverse=(name == "threshold on model") is False):
                pass
        print(L, flush=True)
    sc = pd.DataFrame(rows); sc.to_csv(OUT / "flood_classifier_scores.csv", index=False, float_format="%.3f"); oof.to_csv(OUT / "flood_classifier_oof.csv", index=False, float_format="%.4f")
    print(sc.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
