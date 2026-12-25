"""Temporal validation of the local calibration (model B) in dry years that were not used to calibrate it.

For each test year Y the calibration (src/q_v4_calibrate.py, harmonics + slope + working-week terms, ridge, as in the operational chain) is fitted on the discharge of the
station up to 31 Dec of Y-1 and applied to year Y. The regional prediction (spatial cross-validation, data/Level2/q_v5/cv_predictions.csv) is the uncalibrated reference and
the day-of-year median of the calibration years is a no-model reference ('climatology'); 'calibrated_low' adds a low-flow term to the calibration (src/calibration_drought_validation.py, calibrate_hinge). Dry test years: 2003, 2011, 2015, 2018, 2022, 2026; controls: 2012, 2017, 2021, 2024, 2025.
Scores per station, July to November (the dry season), then medians over stations:
  nse, nse_log, volume bias %, bias on the days below the station's own 25th percentile of the calibration years, relative error of the annual 7-day minimum (NM7Q),
  and the water deficit below Q347 (million m3, the quantity that sizes a drought storage): modeled over observed, summed over the stations with a deficit.
Outputs: data/Level2/q_v6/calibration_temporal_<tag>.csv (station-year), calibration_temporal_summary_<tag>.csv, figures/calibration_temporal.png. Usage: python src/calibration_drought_validation.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from q_v4_calibrate import _design, calibrate  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/Level2/q_v6"
DRY = [2003, 2011, 2015, 2018, 2022, 2026]; CONTROL = [2012, 2017, 2021, 2024, 2025]


def nse(o, p):
    return 1 - ((o - p) ** 2).sum() / ((o - o.mean()) ** 2).sum()


def calibrate_hinge(d, cal_end, harm=2, lam=10.0, min_days=1095):
    """Variant of the calibration with an extra term for low flows: max(q25 - log(pred + e), 0), q25 = 25th percentile of the calibration predictions (log), fitted on the calibration years only."""
    out = []
    for s, g in d.groupby("station"):
        tr = g[(g.date <= cal_end) & g.Q.notna()]; te = g[g.date > cal_end]
        if len(tr) < min_days or len(te) == 0:
            continue
        e = 0.01 * tr.Q.mean(); lp_tr = np.log(tr.pred.to_numpy() + e); pm = lp_tr.mean(); k = np.quantile(lp_tr, 0.25)
        A = np.column_stack([_design(tr, lp_tr, pm, harm, True, True), np.maximum(k - lp_tr, 0)]); r = np.log(tr.Q.to_numpy() + e) - lp_tr
        pen = lam * np.eye(A.shape[1]); pen[0, 0] = 0
        beta = np.linalg.solve(A.T @ A + pen * len(tr) / 1000, A.T @ r)
        te = te.copy(); lp = np.log(te.pred.to_numpy() + e)
        te["cal_hinge"] = np.maximum(np.exp(lp + np.column_stack([_design(te, lp, pm, harm, True, True), np.maximum(k - lp, 0)]) @ beta) - e, 0); out.append(te)
    return pd.concat(out)


def main(tag="2026-12-25"):
    cv = pd.read_csv(ROOT / "data/Level2/q_v5/cv_predictions.csv", dtype={"station": str}, parse_dates=["date"])[["station", "date", "Q", "pred"]]
    q347 = pd.read_csv(ROOT / "data/Level2/river_storage_by_station_year.csv", dtype={"station": str}).groupby("station").Q347_ref.first()
    rows = []
    for Y in DRY + CONTROL:
        c = calibrate(cv, f"{Y - 1}-12-31", 2, True, 10, cal=True)
        c = c.merge(calibrate_hinge(cv, f"{Y - 1}-12-31")[["station", "date", "cal_hinge"]], on=["station", "date"], how="left"); c = c[(c.date.dt.year == Y)]
        for s, g in c.groupby("station"):
            hist = cv[(cv.station == s) & (cv.date <= f"{Y - 1}-12-31") & cv.Q.notna()]
            clim = hist.groupby(hist.date.dt.dayofyear).Q.median()
            g = g[g.Q.notna() & (g.Q > 0)].copy(); g["clim"] = g.date.dt.dayofyear.map(clim).rolling(15, center=True, min_periods=1).mean().to_numpy()
            if len(g) < 200:
                continue
            q25 = hist.Q.quantile(0.25); j = g[g.date.dt.month.between(7, 11)]
            if len(j) < 100:
                continue
            row = dict(year=Y, station=s, dry=Y in DRY)
            for name, col in (("regional", "pred"), ("calibrated", "cal"), ("calibrated_low", "cal_hinge"), ("climatology", "clim")):
                m = j[col]; low = j.Q < q25
                row.update({f"{name}_nse": nse(j.Q, m), f"{name}_nse_log": nse(np.log(j.Q + .01), np.log(m + .01)), f"{name}_bias": 100 * (m.sum() / j.Q.sum() - 1),
                            f"{name}_lowbias": 100 * (m[low].sum() / j.Q[low].sum() - 1) if low.sum() > 10 else np.nan})
                a, b = g.set_index("date").Q.rolling(7).mean().min(), g.set_index("date")[col].rolling(7).mean().min()
                row[f"{name}_nm7q_err"] = 100 * (b / a - 1)
                if s in q347.index:
                    row[f"{name}_deficit"] = np.clip(q347[s] - m, 0, None).sum() * 86400 / 1e6   # million m3 below Q347 over Jul-Nov
            if s in q347.index:
                row["obs_deficit"] = np.clip(q347[s] - j.Q, 0, None).sum() * 86400 / 1e6
            rows.append(row)
        print(Y, "done", flush=True)
    R = pd.DataFrame(rows); R.to_csv(OUT / f"calibration_temporal_{tag}.csv", index=False, float_format="%.3f")
    sm = []
    for Y, g in R.groupby("year"):
        r = dict(year=Y, dry=bool(g.dry.iloc[0]), n=len(g))
        for name in ("regional", "calibrated", "calibrated_low", "climatology"):
            for k in ("nse", "nse_log", "bias", "lowbias", "nm7q_err"):
                r[f"{name}_{k}"] = g[f"{name}_{k}"].median()
            d = g.dropna(subset=["obs_deficit"]); d = d[d.obs_deficit > 0]
            r[f"{name}_deficit_ratio"] = d[f"{name}_deficit"].sum() / d.obs_deficit.sum() if len(d) else np.nan
        r["n_deficit_stations"] = int((g.obs_deficit > 0).sum()); sm.append(r)
    S = pd.DataFrame(sm); S.to_csv(OUT / f"calibration_temporal_summary_{tag}.csv", index=False, float_format="%.3f")
    print(S.round(2).T.to_string())
    figure(S)


def figure(S):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2)); x = np.arange(len(S)); w = 0.2; lab = [f"{y}{'*' if d else ''}" for y, d in zip(S.year, S.dry)]
    for a, (k, t) in zip(ax, [("lowbias", "Bias on low-flow days, Jul-Nov (%)"), ("nse_log", "NSE of log discharge, Jul-Nov"), ("deficit_ratio", "Deficit below Q347: model / observed")]):
        for i, (n, c) in enumerate([("regional", "#d6604d"), ("calibrated", "#2e7d32"), ("calibrated_low", "#1b6ca8"), ("climatology", "#999999")]):
            a.bar(x + (i - 1.5) * w, S[f"{n}_{k}"], w, color=c, label=n)
        a.set_xticks(x); a.set_xticklabels(lab, rotation=45, fontsize=8); a.set_title(t, fontsize=10); a.axhline(1 if k == "deficit_ratio" else 0, color="k", lw=0.6)
    ax[0].legend(frameon=False, fontsize=8); fig.text(0.5, 0.01, "* dry year; calibration on the years before the test year only", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(ROOT / "figures/calibration_temporal.png", dpi=130)


if __name__ == "__main__":
    main()
