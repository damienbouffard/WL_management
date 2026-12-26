"""Catalogue check and residual-flow deficits at the Aargau-service stations.

(1) Catalogue check: Q347 of the catalogue (stations_meta_2026-12-26.csv, hand-copied from the web service) against Q347 computed from the daily series
    (discharge exceeded 347 days a year, 5th percentile of daily means, 2004-2025); coordinates against the matched BAFU catchment (ag_match, outlet distance).
(2) Residual flow ("Restwasser Minimum") = legal minimum discharge of the station. Per year: days with Q below it and the volume missing to keep it
    (sum of max(Qmin - Q, 0) x 86400 s), from observations and from model A v6 at the matched catchment (blind: stations not in training).
Outputs: data/Level2/ag_hydrometrie/ag_catalogue_check_2026-12-26.csv, ag_residual_deficit_by_year_2026-12-26.csv ; figures/ag_residual_flows.png
Run from the project root: python src/ag_residual_flows.py   (after src/ag_stations_eval.py)
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent.parent; D2 = ROOT / "data/Level2/ag_hydrometrie"; N = ROOT / "data/Level2/national"
meta = pd.read_csv(ROOT / "data/Level0/ag_hydrometrie/stations_meta_2026-12-26.csv", sep=";").set_index("station_no")
M = pd.read_csv(D2 / "ag_match_2026-12-26.csv").set_index("station_no")
ids = pd.read_csv(N / "ids.csv"); col = {e: i for i, e in enumerate(ids.EZGNR)}
Q = np.load(N / "q_sim_v6.npy", mmap_mode="r"); qd = pd.to_datetime(pd.read_csv(N / "dates.csv")["date"])
chk, rows = [], []
for s, m in M.iterrows():
    f = next(iter(D2.glob(f"{s}_*_Q_daily.csv")), None)
    if f is None: continue
    o = pd.read_csv(f, index_col=0, parse_dates=True).value.dropna(); o = o[o.index <= "2025-12-31"]
    r = meta.loc[s]
    q347 = np.nan
    if len(o) > 1000:
        ann = o.groupby(o.index.year).apply(lambda x: x.quantile(0.05) if len(x) > 300 else np.nan).dropna(); q347 = float(ann.mean())   # mean of yearly Q347
    chk.append(dict(station_no=s, river=r.river, name=r["name"], area_catalogue=r.area_km2, area_bafu=m.area_km2, area_ratio=m.area_ratio, outlet_dist_m=m.outlet_dist_m,
                    q347_catalogue=r.Q347_m3s, q347_series=round(q347, 3) if q347 == q347 else np.nan,
                    ratio=round(q347 / r.Q347_m3s, 2) if q347 == q347 and r.Q347_m3s > 0 else np.nan, years=int(o.index.year.nunique()), unit_suspect=bool(r.Q347_m3s > 0 and q347 == q347 and not 0.3 < q347 / r.Q347_m3s < 3)))
    rm = r.restwasser_min_m3s
    if rm == rm and rm > 0 and m.EZGNR == m.EZGNR:
        mod = pd.Series(np.asarray(Q[:, col[int(m.EZGNR)]]), index=qd)
        j = pd.concat([o.rename("obs"), mod.rename("sim")], axis=1).dropna(); j = j[j.index >= "2004-01-01"]
        for y, g in j.groupby(j.index.year):
            if len(g) < 330: continue
            rows.append(dict(station_no=s, river=r.river, name=r["name"], year=y, restwasser_min=rm, days_below_obs=int((g.obs < rm).sum()), days_below_model=int((g.sim < rm).sum()),
                             deficit_obs_Mm3=((rm - g.obs).clip(lower=0) * 86400).sum() / 1e6, deficit_model_Mm3=((rm - g.sim).clip(lower=0) * 86400).sum() / 1e6))
C = pd.DataFrame(chk); C.to_csv(D2 / "ag_catalogue_check_2026-12-26.csv", index=False)
R = pd.DataFrame(rows); R.round(4).to_csv(D2 / "ag_residual_deficit_by_year_2026-12-26.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(C[["station_no", "name", "area_ratio", "outlet_dist_m", "q347_catalogue", "q347_series", "ratio", "unit_suspect"]].to_string())
print("Q347 ratio series/catalogue: median", C.ratio.median(), "IQR", C.ratio.quantile([.25, .75]).tolist(), "; flagged:", C[C.unit_suspect].station_no.tolist())
S = R.groupby("station_no").agg(river=("river", "first"), name=("name", "first"), rm=("restwasser_min", "first"), years=("year", "count"), d_obs=("days_below_obs", "mean"), d_mod=("days_below_model", "mean"),
                                  def_obs=("deficit_obs_Mm3", "mean"), def_mod=("deficit_model_Mm3", "mean")); S["corr_years_days"] = R.groupby("station_no").apply(lambda g: g.days_below_obs.corr(g.days_below_model))
print(S.round(3).to_string()); print("drought years 2003/2018/2022: obs days below")
print(R[R.year.isin([2003, 2018, 2022])].pivot(index="station_no", columns="year", values="days_below_obs").round(0).to_string())
print(R.groupby("year")[["days_below_obs", "days_below_model"]].mean().round(1).T.to_string())
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2)); y = R.groupby("year")[["days_below_obs", "days_below_model"]].mean()
ax[0].plot(y.index, y.days_below_obs, "o-", label="observed"); ax[0].plot(y.index, y.days_below_model, "s--", label="model A v6"); ax[0].set_ylabel("days per year below Restwasser minimum (mean of stations)"); ax[0].legend()
ax[1].scatter(R.deficit_obs_Mm3, R.deficit_model_Mm3, s=8, alpha=.6); mx = max(R.deficit_obs_Mm3.max(), R.deficit_model_Mm3.max()); ax[1].plot([0, mx], [0, mx], "k--", lw=.8)
ax[1].set_xlabel("observed deficit (Mm$^3$/yr)"); ax[1].set_ylabel("model deficit (Mm$^3$/yr)"); fig.tight_layout(); fig.savefig(ROOT / "figures/ag_residual_flows.png", dpi=130)
