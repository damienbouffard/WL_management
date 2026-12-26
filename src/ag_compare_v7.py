"""National comparison of the models retrained with the Aargau-service stations (Q v7, T v5n) with the previous ones (Q v6, T v4n), both already trained with Vaud.
(1) Change over all catchments: mean discharge (ratio v7/v6, by catchment size class and by 1 deg x 1 deg cell), correlation of daily series, change of the 5th percentile (low flow);
    same for temperature (difference in mean and in summer mean, deg C) over the predicted period.
(2) Scores at the stations: BAFU stations (trained on by both: fit, not a test), Aargau-service stations (trained on by v7/v5n only: v7/v5n is an in-sample fit, v6/v4n a blind test).
(3) Where the change is largest. Outputs: data/Level2/national/v7_vs_v6_catchments_2026-12-26.csv, data/Level2/ag_hydrometrie/v7_vs_v6_summary_2026-12-26.csv, figures/v7_vs_v6.png
Run from the project root after national_predict_ag.py and national_wt_v3.py --ag."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent.parent; N = ROOT / "data/Level2/national"; D2 = ROOT / "data/Level2/ag_hydrometrie"
ids = pd.read_csv(N / "ids.csv"); qd = pd.to_datetime(pd.read_csv(N / "dates.csv")["date"]); td = pd.to_datetime(pd.read_csv(N / "wt_v3n_dates.csv")["date"])
Q6, Q7 = np.load(N / "q_sim_v6.npy", mmap_mode="r"), np.load(N / "q_sim_v7.npy", mmap_mode="r")
T4, T5 = np.load(N / "wt_v4n.npy", mmap_mode="r"), np.load(N / "wt_v5n.npy", mmap_mode="r")
O = pd.read_csv(N / "catchment_outlets_2026-12-25.csv").set_index("EZGNR")
sel = np.where((qd >= "2010-01-01") & (qd <= "2025-12-31"))[0]
a6, a7 = np.asarray(Q6[sel]), np.asarray(Q7[sel])
c = pd.DataFrame({"EZGNR": ids.EZGNR, "area_km2": ids.area_km2, "q6_mean": np.nanmean(a6, 0), "q7_mean": np.nanmean(a7, 0), "q6_p5": np.nanpercentile(a6, 5, 0), "q7_p5": np.nanpercentile(a7, 5, 0)})
c["ratio_mean"] = c.q7_mean / c.q6_mean; c["ratio_p5"] = c.q7_mean * 0 + c.q7_p5 / c.q6_p5
x6 = a6 - a6.mean(0); x7 = a7 - a7.mean(0); c["corr"] = (x6 * x7).sum(0) / np.sqrt((x6 ** 2).sum(0) * (x7 ** 2).sum(0))
tsel = np.where(td >= "2024-10-01")[0]; t4, t5 = np.asarray(T4[:, :]), np.asarray(T5[:, :]); sm = pd.DatetimeIndex(td).month.isin([6, 7, 8])
c["t_diff_mean"] = np.nanmean(t5 - t4, 0); c["t_diff_summer"] = np.nanmean((t5 - t4)[sm], 0)
c["x"] = O.outlet_x.reindex(c.EZGNR).to_numpy(); c["y"] = O.outlet_y.reindex(c.EZGNR).to_numpy(); c["river"] = O.river.reindex(c.EZGNR).to_numpy()
c.round(4).to_csv(N / "v7_vs_v6_catchments_2026-12-26.csv", index=False)
cls = pd.cut(c.area_km2, [0, 10, 50, 200, 1000, 1e6], labels=["5-10", "10-50", "50-200", "200-1000", ">1000"])
g = c.groupby(cls, observed=True).agg(n=("EZGNR", "size"), ratio_mean_median=("ratio_mean", "median"), ratio_mean_p05=("ratio_mean", lambda s: s.quantile(.05)), ratio_mean_p95=("ratio_mean", lambda s: s.quantile(.95)),
                                      ratio_p5_median=("ratio_p5", "median"), corr_median=("corr", "median"), t_mean=("t_diff_mean", "median"), t_summer=("t_diff_summer", "median"))
print("(1) all catchments 2010-2025 (Q) / Oct 2024-Dec 2026 (T), by area class (km2)"); print(g.round(3).to_string())
ctr = (c.x < 2.65e6) & (c.x > 2.60e6)
print("Q ratio v7/v6: overall median", round(c.ratio_mean.median(), 3), "| share of catchments with |change| > 10 %:", round((np.abs(c.ratio_mean - 1) > .1).mean() * 100, 1), "% ; > 25 %:", round((np.abs(c.ratio_mean - 1) > .25).mean() * 100, 1), "%")
print("T summer difference v5n - v4n: median", round(c.t_diff_summer.median(), 2), "5-95 %:", c.t_diff_summer.quantile([.05, .95]).round(2).tolist())
# regions: Mittelland north of the Alps (Aargau box) vs rest
box = (c.x > 2.62e6) & (c.x < 2.70e6) & (c.y > 1.22e6) & (c.y < 1.275e6)
r = pd.DataFrame({"region": ["Aargau box (LV95 2.62-2.70e6, 1.22-1.275e6)", "rest of Switzerland"], "n": [int(box.sum()), int((~box).sum())],
                  "Q ratio median": [c.ratio_mean[box].median(), c.ratio_mean[~box].median()], "Q ratio p5 median": [c.ratio_p5[box].median(), c.ratio_p5[~box].median()],
                  "T summer diff": [c.t_diff_summer[box].median(), c.t_diff_summer[~box].median()]}); print(r.round(3).to_string(index=False))
big = c.reindex(c.ratio_mean.sub(1).abs().sort_values(ascending=False).index[:12])[["EZGNR", "river", "area_km2", "ratio_mean", "ratio_p5", "corr"]]; print("largest changes:"); print(big.round(2).to_string(index=False))
# (2) stations
col = {e: i for i, e in enumerate(ids.EZGNR)}
M = pd.read_csv(D2 / "ag_match_2026-12-26.csv"); M = M[M.flag.str.startswith("reliable")]
rows = []
for r_ in M.itertuples():
    f = next(iter(D2.glob(f"{r_.station_no}_*_Q_daily.csv")), None); j = col[int(r_.EZGNR)]
    o = pd.read_csv(f, index_col=0, parse_dates=True).value.dropna(); o = o[(o.index >= "1999-01-01") & (o.index <= "2025-12-31")]
    row = dict(station_no=r_.station_no, river=r_.river)
    for v, A in (("v6", Q6), ("v7", Q7)):
        m = pd.Series(np.asarray(A[:, j]), index=qd).reindex(o.index); k = m.notna(); oo, mm = o[k], m[k]
        row[f"nse_{v}"] = 1 - ((oo - mm) ** 2).sum() / ((oo - oo.mean()) ** 2).sum(); row[f"bias_{v}"] = 100 * (mm.mean() / oo.mean() - 1)
        lo, lm = np.log(oo + .01 * oo.mean()), np.log(mm + .01 * oo.mean()); row[f"nselog_{v}"] = 1 - ((lo - lm) ** 2).sum() / ((lo - lo.mean()) ** 2).sum()
    f = next(iter(D2.glob(f"{r_.station_no}_*_T_daily.csv")), None)
    if f is not None:
        o = pd.read_csv(f, index_col=0, parse_dates=True).value.dropna()
        for v, A in (("v4n", T4), ("v5n", T5)):
            m = pd.Series(np.asarray(A[:, j]), index=td).reindex(o.index).dropna(); oo = o.reindex(m.index).dropna(); mm = m.reindex(oo.index)
            if len(oo) > 200: row[f"trmse_{v}"] = float(np.sqrt(((oo - mm) ** 2).mean())); row[f"tbias_{v}"] = float((mm - oo).mean())
    rows.append(row)
S = pd.DataFrame(rows); S.round(3).to_csv(D2 / "v7_vs_v6_summary_2026-12-26.csv", index=False)
print("(2) Aargau-service stations (v7/v5n trained on them: in-sample)"); print(S[[c_ for c_ in S.columns if c_.startswith(("nse_", "bias_", "nselog_", "trmse_"))]].median().round(3).to_string())
# BAFU stations: fit of both
bs = pd.read_csv(ROOT / "data/Level1/station_static.csv"); 
fig, ax = plt.subplots(1, 3, figsize=(14, 4.4))
ax[0].hist(np.clip(c.ratio_mean, .5, 1.5), 60, color="#1b6ca8"); ax[0].set_xlabel("mean Q, v7 / v6 (clipped 0.5-1.5)"); ax[0].set_ylabel("catchments")
sc = ax[1].scatter(c.x, c.y, c=np.clip(c.ratio_mean, .8, 1.2), s=3, cmap="RdBu_r", vmin=.8, vmax=1.2); ax[1].set_aspect("equal"); ax[1].set_title("mean Q v7 / v6"); plt.colorbar(sc, ax=ax[1], shrink=.7)
sc = ax[2].scatter(c.x, c.y, c=np.clip(c.t_diff_summer, -1.5, 1.5), s=3, cmap="RdBu_r", vmin=-1.5, vmax=1.5); ax[2].set_aspect("equal"); ax[2].set_title("summer T, v5n - v4n (deg C)"); plt.colorbar(sc, ax=ax[2], shrink=.7)
for a in ax[1:]: a.set_xticks([]); a.set_yticks([])
fig.tight_layout(); fig.savefig(ROOT / "figures/v7_vs_v6.png", dpi=130)
