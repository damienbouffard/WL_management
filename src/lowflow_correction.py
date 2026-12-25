"""Correction of the low-flow overestimate of the regional model at sites without a gauge, estimated from catchment descriptors and tested on stations left out.

Low days of a station are the days on which the regional prediction is below its own 25th percentile (1999-2025), a rule that needs no measurement. For each station the
log ratio target = log(sum of observed discharge on these days / sum of predicted discharge) is computed over 1999-2025. A model of this ratio from catchment descriptors is
fitted on the stations outside a spatial block (8 KMeans blocks of the station coordinates, seed 0) and applied to the stations of the block: predicted discharge on the low days is
multiplied by exp(ratio). Variants: none; one constant (median of the training stations); ridge on descriptors; random forest on descriptors.
Scores in the dry years 2003, 2011, 2015, 2018, 2022, 2026 (July-November, median over stations): bias on the low days, and the water deficit below the Q347 of the series (5 % quantile 1999-2025:
observed for the measurement, modeled and corrected for the model, as at an ungauged site), model over observed, summed over the stations with an observed deficit.
Outputs: data/Level2/q_v6/lowflow_correction_<tag>.csv, lowflow_correction_factors_<tag>.csv (factor per station), figures/lowflow_correction.png.  Usage: python src/lowflow_correction.py
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/Level2/q_v6"
DESC = ["area_km2", "mean_z", "mean_s", "rain_mean_annual_mm", "AS_Landwirtschaftsflaechen", "AS_bestockteFlaechen", "AS_unproduktiveFlaechen", "glac_frac", "hp_q", "karst_perc", "hardrock_perc", "unconsol_coarse_perc"]
DRY = [2003, 2011, 2015, 2018, 2022, 2026]


def main(tag="2026-12-25"):
    cv = pd.read_csv(ROOT / "data/Level2/q_v5/cv_predictions.csv", dtype={"station": str}, parse_dates=["date"])[["station", "date", "Q", "pred"]]
    st = pd.read_csv(ROOT / "data/Level1/station_static.csv", dtype={"station": str}).drop_duplicates("station").set_index("station")
    st["glac_frac"] = st.glac_area / (st.area_km2 * 1e6) if st.glac_area.max() > 1000 else st.glac_area / st.area_km2
    st["hp_q"] = st.hp_qturb.fillna(0) * 86.4 / st.area_km2
    sd = pd.read_csv(ROOT / "data/Level2/q_v5/scores.csv", dtype={"station": str}).set_index("station")
    cv = cv[cv.station.isin(sd.index) & cv.pred.notna()].copy()
    a = cv[(cv.date <= "2025-12-31")]
    q25p = a.groupby("station").pred.quantile(0.25)
    cv["low"] = cv.pred < cv.station.map(q25p)
    t = a.assign(low=a.pred < a.station.map(q25p))
    t = t[t.low & t.Q.notna() & (t.Q > 0)].groupby("station").apply(lambda h: np.log(h.Q.sum() / h.pred.sum()), include_groups=False).rename("target")
    D = st.loc[t.index, DESC].copy(); D = D.fillna(D.median()); D["area_km2"] = np.log(D.area_km2); D["hp_q"] = np.log1p(D.hp_q)
    xy = st.loc[t.index, ["x", "y"]]
    blk = pd.Series(KMeans(8, n_init=10, random_state=0).fit_predict(xy), index=t.index)
    print(len(t), "stations; target median %.2f (factor %.2f), sd %.2f" % (t.median(), np.exp(t.median()), t.std()))
    pred = {"none": pd.Series(0.0, index=t.index), "constant": pd.Series(np.nan, index=t.index), "ridge": pd.Series(np.nan, index=t.index), "forest": pd.Series(np.nan, index=t.index)}
    for b in sorted(blk.unique()):
        tr, te = blk != b, blk == b
        pred["constant"][te] = t[tr].median()
        pred["ridge"][te] = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(D[tr], t[tr]).predict(D[te])
        pred["forest"][te] = RandomForestRegressor(300, min_samples_leaf=5, random_state=0, n_jobs=-1).fit(D[tr], t[tr]).predict(D[te])
    sc = {k: (np.sqrt(((v - t) ** 2).mean())) for k, v in pred.items()}
    print("RMSE of the log factor at held-out stations:", {k: round(v, 3) for k, v in sc.items()})
    pd.DataFrame({"target": t, **{f"pred_{k}": v for k, v in pred.items()}}).to_csv(OUT / f"lowflow_correction_factors_{tag}.csv", float_format="%.3f")
    rows = []
    for name, f in pred.items():
        cvc = cv[cv.station.isin(t.index)].copy(); cvc["corr"] = np.where(cvc.low, cvc.pred * np.exp(cvc.station.map(f)), cvc.pred)
        base = cvc[cvc.date <= "2025-12-31"]
        q347o = base.dropna(subset=["Q"]).groupby("station").Q.quantile(0.05); q347m = base.groupby("station")["corr"].quantile(0.05)
        for Y in DRY:
            g = cvc[(cvc.date.dt.year == Y) & cvc.date.dt.month.between(7, 11) & cvc.Q.notna() & (cvc.Q > 0)]
            per = []
            for s, h in g.groupby("station"):
                lo = h[h.low]
                if len(lo) < 10 or s not in q347o.index:
                    continue
                per.append(dict(station=s, lowbias=100 * (lo["corr"].sum() / lo.Q.sum() - 1), obs_def=np.clip(q347o[s] - h.Q, 0, None).sum() * 0.0864, mod_def=np.clip(q347m[s] - h["corr"], 0, None).sum() * 0.0864))
            P = pd.DataFrame(per); d = P[P.obs_def > 0]
            rows.append(dict(variant=name, year=Y, n=len(P), lowbias_median=P.lowbias.median(), deficit_ratio=d.mod_def.sum() / d.obs_def.sum(), deficit_ratio_median=(d.mod_def / d.obs_def).median(), n_deficit=len(d)))
    R = pd.DataFrame(rows); R.to_csv(OUT / f"lowflow_correction_{tag}.csv", index=False, float_format="%.3f")
    print(R.pivot(index="year", columns="variant", values="lowbias_median").round(1).to_string()); print(R.pivot(index="year", columns="variant", values="deficit_ratio").round(2).to_string())
    figure(R, pred, t)


def figure(R, pred, t):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2)); cols = {"none": "#d6604d", "constant": "#999999", "ridge": "#1b6ca8", "forest": "#2e7d32"}
    yrs = sorted(R.year.unique()); x = np.arange(len(yrs)); w = 0.2
    for a, (k, ttl) in zip(ax[:2], [("lowbias_median", "Bias on low days, Jul-Nov (%)"), ("deficit_ratio", "Deficit below Q347: model / observed")]):
        for i, (n, c) in enumerate(cols.items()):
            a.bar(x + (i - 1.5) * w, R[R.variant == n].set_index("year").loc[yrs, k], w, color=c, label=n)
        a.set_xticks(x); a.set_xticklabels(yrs); a.set_title(ttl, fontsize=10); a.axhline(1 if k == "deficit_ratio" else 0, color="k", lw=0.6)
    ax[0].legend(frameon=False, fontsize=8)
    ax[2].scatter(t, pred["forest"], s=14, color="#2e7d32", label="forest"); ax[2].scatter(t, pred["ridge"], s=14, color="#1b6ca8", label="ridge"); lim = [t.min() - .1, t.max() + .1]; ax[2].plot(lim, lim, "k", lw=.6)
    ax[2].set_xlabel("log factor observed / predicted on low days (station)"); ax[2].set_ylabel("predicted at held-out stations"); ax[2].legend(frameon=False, fontsize=8); ax[2].set_title("Factor from descriptors (stations left out)", fontsize=10)
    fig.tight_layout(); fig.savefig(ROOT / "figures/lowflow_correction.png", dpi=130)


if __name__ == "__main__":
    main()
