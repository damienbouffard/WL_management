"""Correction of the underestimated flood peaks of the regional model (tree models cannot predict above the values seen in training).

Idea: a monotone tail ratio. For a model value m (calibrated model of the station, or the regional model) the probability p = F(m) is read in the model's own
distribution of the development years, and the value is multiplied by r(p) = (observed quantile p) / (model quantile p), a smooth function of p that equals 1 at
p <= 0.85 and is held constant above p = 0.999. Two versions:
  station  r(p) of the station itself, from the development years (leave-one-year-out for the development scores, all development years for the test);
  pooled   r(p) = median over the other stations (leave-station-out): needs no discharge record at the station and applies to any catchment, because p is read
           in the catchment's own simulated history (q_sim_v5.npy).
Scores: annual maxima of the observed daily means against the largest model value within +-2 days (median error %, share of years within +-25 %), for the
development years (leave-one-year-out or leave-station-out) and the test 2024-2026 (mapping from the development years only).
Run from the project root: python src/extremes_correction.py
Outputs: data/Level2/quality/extremes_ratio_station.csv (r(p) and model quantiles per station), extremes_correction_scores.csv, extremes_ratio_pooled.csv (the pooled r(p)), figure figures/extremes_correction.png
"""
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/Level2/quality"
P = np.array([0.80, 0.85, 0.90, 0.95, 0.98, 0.99, 0.995, 0.999])
DEV_END = "2023-12-31"


def ratios(m, o):
    """r at the grid P from days where model and observation exist; 1 at p <= 0.85."""
    d = pd.concat([m, o], axis=1).dropna(); d.columns = ["m", "o"]
    if len(d) < 1500:
        return None
    qm, qo = np.quantile(d.m, P), np.quantile(d.o, P); r = np.where(qm > 0, qo / np.maximum(qm, 1e-6), 1.0); r[P <= 0.85] = 1.0
    return np.clip(r, 0.5, 4.0), qm


def apply(m, r, qm):
    """m (array): probability in the model distribution (quantiles qm at P), then factor interp(r); constant beyond the last grid point."""
    p = np.interp(m, qm, P, left=0.0, right=P[-1]); return m * np.interp(p, P, r)


def annual_max_error(o, m):
    """Per hydrological-calendar year: model maximum within +-2 days of the observed maximum over the observed maximum."""
    rows = []
    for y, g in o.groupby(o.index.year):
        if g.notna().sum() < 330:
            continue
        t = g.idxmax(); w = m.loc[t - pd.Timedelta(days=2):t + pd.Timedelta(days=2)]
        if w.notna().any():
            rows.append((y, float(w.max() / g.max() - 1)))
    return pd.DataFrame(rows, columns=["year", "err"])


def load_station_ratios():
    """{station: (ratio array, model quantiles)} written by main(); used by forecast_chain.py to report realistic peak discharges."""
    t = pd.read_csv(OUT / "extremes_ratio_station.csv", dtype={"station": str})
    return {s: (g.ratio.to_numpy(), g.q_model.to_numpy()) for s, g in t.groupby("station")}


def main():
    cv = pd.read_csv(ROOT / "data/Level2/q_v5/cv_predictions.csv", dtype={"station": str}, parse_dates=["date"])
    col = "cal" if "cal" in cv.columns else "pred"
    ser = {s: (g.set_index("date")[col], g.set_index("date")["Q"]) for s, g in cv.groupby("station")}
    # pooled ratios, development years only
    R = {}
    for s, (m, o) in ser.items():
        dm, do = m[:DEV_END], o[:DEV_END]; r = ratios(dm, do)
        if r is not None:
            R[s] = r
    pool = np.median(np.stack([r[0] for r in R.values()]), axis=0); pd.DataFrame({"p": P, "r_pooled": pool, "r_q25": np.quantile(np.stack([r[0] for r in R.values()]), 0.25, axis=0), "r_q75": np.quantile(np.stack([r[0] for r in R.values()]), 0.75, axis=0)}).to_csv(OUT / "extremes_ratio_pooled.csv", index=False, float_format="%.3f")
    pd.DataFrame([dict(station=s, p=P[i], q_model=R[s][1][i], ratio=R[s][0][i]) for s in R for i in range(len(P))]).to_csv(OUT / "extremes_ratio_station.csv", index=False, float_format="%.4f")
    rows = []
    for s, (m, o) in ser.items():
        if s not in R:
            continue
        qm = R[s][1]; others = np.median(np.stack([v[0] for k, v in R.items() if k != s]), axis=0)
        for per, (a, b) in (("development (leave-one-year-out)", ("1999-01-01", DEV_END)), ("test 2024-2026", ("2024-01-01", "2026-12-31"))):
            mm, oo = m[a:b], o[a:b]
            if per.startswith("dev"):
                st_c, po_c = [], []
                for y in sorted(set(mm.index.year)):   # leave one year out: the station ratio is recomputed without year y
                    keep = (m[:DEV_END].index.year != y); r_, q_ = ratios(m[:DEV_END][keep], o[:DEV_END][keep]) or (None, None)
                    if r_ is None:
                        continue
                    sel = mm.index.year == y; st_c.append(pd.Series(apply(mm[sel].to_numpy(), r_, q_), index=mm.index[sel])); po_c.append(pd.Series(apply(mm[sel].to_numpy(), others, q_), index=mm.index[sel]))
                if not st_c:
                    continue
                cs, cp = pd.concat(st_c), pd.concat(po_c)
            else:
                cs, cp = pd.Series(apply(mm.to_numpy(), R[s][0], qm), index=mm.index), pd.Series(apply(mm.to_numpy(), others, qm), index=mm.index)
            for name, x in (("uncorrected", mm), ("station ratio", cs), ("pooled ratio", cp)):
                e = annual_max_error(oo, x)
                for r_ in e.itertuples():
                    rows.append(dict(station=s, period=per, model=name, year=r_.year, err=r_.err))
    d = pd.DataFrame(rows); d.to_csv(OUT / "extremes_correction_years.csv", index=False, float_format="%.4f")
    t = d.groupby(["period", "model"]).err.agg(median_error_pct=lambda x: 100 * x.median(), mean_abs_error_pct=lambda x: 100 * x.abs().mean(), share_within_25pct=lambda x: (x.abs() <= 0.25).mean(), n="size").round(3).reset_index()
    t.to_csv(OUT / "extremes_correction_scores.csv", index=False); print(t.to_string(index=False))
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    for a, per in zip(ax, d.period.unique()):
        for nm, c in (("uncorrected", "#999"), ("station ratio", "#2e7d32"), ("pooled ratio", "#1b6ca8")):
            x = d[(d.period == per) & (d.model == nm)].err * 100; a.hist(x.clip(-80, 80), bins=np.arange(-80, 82, 5), histtype="step", color=c, lw=1.5, label=f"{nm} (median {x.median():.0f} %)")
        a.axvline(0, color="k", lw=0.7); a.set_title(per, fontsize=9); a.set_xlabel("error of the annual maximum (%)"); a.legend(frameon=False, fontsize=7)
    fig.savefig(ROOT / "figures/extremes_correction.png", dpi=130)


if __name__ == "__main__":
    main()
