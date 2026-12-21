"""Expected typical error of the modelled discharge and water temperature in every catchment.

Error at gauged stations, always out of sample (the station was not used to train the model that is evaluated):
  Q : median of |ln(model / observed)| over the days up to 2025 (domain-C stations: spatial CV; other stations: the national model,
      which never saw them; these are mostly regulated or diverted rivers)
  T : RMSE of the spatial CV
A random forest relates this error to catchment descriptors (size, altitude, slope, glaciers, lakes, hydropower, distance to the nearest
gauge) and is applied to all catchments. Its own skill is measured by spatial-block CV and printed: it is modest, so the map shows classes.
Output: data/Level2/national/uncertainty.csv (EZGNR, q_pct, wt_rmse). Run from the project root: python src/reach_uncertainty.py
"""
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from water_balance import read_station  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
L1, L2, N = ROOT / "data/Level1", ROOT / "data/Level2", ROOT / "data/Level2/national"

ids = pd.read_csv(N / "ids.csv")
ez = pd.read_csv(L1 / "catchments/ezg_all_static.csv").drop_duplicates("EZGNR").set_index("EZGNR").reindex(ids.EZGNR)
hp = pd.read_csv(L1 / "catchments/hydropower_features.csv").set_index("EZGNR").reindex(ids.EZGNR).fillna(0)
gl = pd.read_csv(L1 / "catchments/glacier_features.csv").set_index("EZGNR").reindex(ids.EZGNR).fillna(0)
area = ez.area_km2.to_numpy()
F = pd.DataFrame(dict(log_area=np.log10(np.maximum(area, 0.1)), mean_z=ez.mean_z.to_numpy(), mean_s=ez.mean_s.to_numpy(),
                      glac=gl.glac_frac.to_numpy(), water=ez.CLC_Wasserflaechen.to_numpy(),
                      hp=np.log1p(hp.hp_qturb_m3s.to_numpy() * 86.4 / area), res=np.log1p(hp.res_vol_Mm3.to_numpy() * 1e3 / area)), index=ids.EZGNR)
xy = np.c_[ez.x.to_numpy(float), ez.y.to_numpy(float)]

st = pd.read_csv(L1 / "station_domain.csv", dtype={"station": str}).drop_duplicates("station").set_index("station")
dom = st[st.dom_C.astype(bool)]
tree = cKDTree(dom[["x", "y"]].to_numpy(float))


def distance_km(points, own=None):
    """Distance to the nearest training station; for a training station itself, to the nearest other one."""
    d, i = tree.query(points, k=2)
    if own is None:
        return d[:, 0] / 1000
    same = dom.index.to_numpy()[i[:, 0]] == own
    return np.where(same, d[:, 1], d[:, 0]) / 1000


ezx = ez[["x", "y"]].to_numpy(float)
if np.nanmax(ezx) < 1e5 or not np.isfinite(ezx).all():
    raise SystemExit("unexpected catchment coordinates")
F["dist"] = distance_km(ezx)

dates = pd.DatetimeIndex(pd.read_csv(N / "dates.csv")["date"])
QS = np.load(N / "q_sim_v5.npy", mmap_mode="r"); col = {int(e): i for i, e in enumerate(ids.EZGNR)}
cv = pd.read_csv(L2 / "q_v5/cv_predictions.csv", dtype={"station": str}, parse_dates=["date"])
cv = {k: g.set_index("date").pred for k, g in cv.groupby("station")}


def q_error(no, row):
    try:
        o = read_station(no, "Q")
    except FileNotFoundError:
        return np.nan
    m = cv.get(no)
    if m is None:
        j = col.get(int(row.EZGNR))
        if j is None:
            return np.nan
        m = pd.Series(np.asarray(QS[:, j], float), index=dates)
    d = pd.concat([o.rename("o"), m.rename("m")], axis=1, join="inner").loc[:"2025-12-31"].dropna()
    if len(d) < 3 * 365:
        return np.nan
    e = 0.01 * d.o.mean()
    return float(np.median(np.abs(np.log((np.maximum(d.m, 0) + e) / (np.maximum(d.o, 0) + e)))))


wt = pd.read_csv(L2 / "wt_v3/scores.csv", dtype={"station": str}).set_index("station").RMSE


def fit(name, err):
    s = st.loc[err.index]
    j = s.EZGNR.astype(int)
    keep = j.isin(F.index).to_numpy(); s, j, err = s[keep], j[keep], err[keep]
    A = F.loc[j].copy(); A["dist"] = distance_km(s[["x", "y"]].to_numpy(float), own=s.index.to_numpy())
    y = np.log(np.clip(err.to_numpy(), 0.03, 3))
    groups = KMeans(10, n_init=10, random_state=0).fit_predict(s[["x", "y"]])
    rf = lambda: RandomForestRegressor(n_estimators=500, min_samples_leaf=8, max_features=0.5, random_state=0, n_jobs=3)
    oof = np.zeros(len(y)); const = np.zeros(len(y))
    for tr, te in GroupKFold(10).split(A, y, groups):
        oof[te] = rf().fit(A.iloc[tr], y[tr]).predict(A.iloc[te]); const[te] = np.median(y[tr])
    print(f"{name}: {len(y)} stations; spatial CV of the error model: rank correlation {spearmanr(oof, y).statistic:.2f}, "
          f"mean absolute error {np.abs(np.exp(oof) - np.exp(y)).mean():.3f} against {np.abs(np.exp(const) - np.exp(y)).mean():.3f} for a single constant")
    if name == "Q":   # do the classes of the map separate the stations in the spatial CV?
        pc = 100 * (np.exp(np.exp(oof)) - 1); obs = 100 * (np.exp(err.to_numpy()) - 1)
        for lab, m in (("< 35 %", pc < 35), ("35-50 %", (pc >= 35) & (pc < 50)), (">= 50 %", pc >= 50)):
            print(f"  class {lab}: {m.sum()} stations, observed median error {np.median(obs[m]):.0f} %, 3rd quartile {np.percentile(obs[m], 75):.0f} %")
    return np.exp(rf().fit(A, y).predict(F))


eq = pd.Series({no: q_error(no, r) for no, r in st.iterrows()}).dropna()
out = pd.DataFrame({"EZGNR": ids.EZGNR})
out["q_pct"] = 100 * (np.exp(fit("Q", eq)) - 1)
out["wt_rmse"] = fit("T", wt[wt.index.isin(st.index)])
out.to_csv(N / "uncertainty.csv", index=False, float_format="%.2f")
print(out[["q_pct", "wt_rmse"]].describe().round(2).to_string())
