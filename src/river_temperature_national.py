"""Apply the river-temperature model (river_temperature.py) to every national catchment for the hot summers 2003, 2015, 2018 and 2022 (June-September),
plus the mean summer climate, without discharge features (the no-discharge variant is as good in cross-validation, RMSE 1.38 C, and does not depend on simulated flow). Lakes and hydropower are only represented
by the share of lake area of the catchment: temperature of lake-fed and regulated rivers is less certain.
Output: data/Level2/national/wt_summer_{year}.npy (days x catchments, deg C), wt_summary.csv (mean and 95th percentile of daily temperature in JJA per year),
        figures/river_temperature_maps.png
Run from the project root: python src/river_temperature_national.py
"""
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from regional_features import all_features

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
N = ROOT / "data/Level2/national"
ids = pd.read_csv(N / "ids.csv"); dates = pd.DatetimeIndex(pd.read_csv(N / "dates.csv")["date"])
rain, tabs, swe, melt, winp = (np.load(N / f"{k}.npy", mmap_mode="r") for k in ("rain", "tabs", "swe", "melt", "winp"))
Q = np.load(N / "q_sim.npy", mmap_mode="r")
ez = pd.read_csv(ROOT / "data/Level1/catchments/ezg_all_static.csv").set_index("EZGNR")
model = lgb.Booster(model_file=str(ROOT / "data/Level2/models/river_temp_v1_noq.txt"))
FE = pd.read_csv(ROOT / "data/Level2/models/river_temp_v1_noq_features.csv", header=None)[0].tolist()
YEARS = [2003, 2015, 2018, 2022]
sel = np.where(dates.year.isin(YEARS) & dates.month.isin([6, 7, 8, 9]))[0]


def build(j):
    p = pd.Series(np.asarray(rain[:, j]), index=dates); t = pd.Series(np.asarray(tabs[:, j]), index=dates)
    sn = pd.DataFrame({"swe_mm": np.asarray(swe[:, j]), "melt_mm": np.asarray(melt[:, j]), "water_input_mm": np.asarray(winp[:, j])}, index=dates)
    f = all_features(p, t, sn)
    f["Tmean14"] = t.rolling(14, min_periods=14).mean()
    q = pd.Series(np.asarray(Q[:, j], dtype=float), index=dates) * 86.4 / ids.area_km2[j]
    f["q_mm"] = q; f["q_mm_roll7"] = q.rolling(7, min_periods=4).mean()
    for n in (30, 90):
        f[f"qrel{n}"] = q / q.rolling(n, min_periods=n // 2).mean()
    row = ez.loc[ids.EZGNR[j]]
    for c in ("mean_z", "area_km2", "CLC_Wasserflaechen", "mean_s", "x_300", "x300_600", "x600_900", "x900_1200", "x1200_1500", "x1500_2000", "x2000_2500", "x2500_3000", "x3000_"):
        f[c] = row[c]
    return f.iloc[sel][FE].to_numpy(np.float32)


if __name__ == "__main__":
    from multiprocessing import Pool
    out = np.full((len(sel), len(ids)), np.nan, np.float32)
    with Pool(4) as pool:
        for a in range(0, len(ids), 400):
            js = list(range(a, min(a + 400, len(ids))))
            X = np.concatenate(pool.map(build, js))
            ok = ~np.isnan(X).any(axis=1)
            y = np.full(len(X), np.nan, np.float32); y[ok] = model.predict(X[ok], num_threads=4)
            out[:, js] = y.reshape(len(js), len(sel)).T
            print(a, "/", len(ids), flush=True)
    d = dates[sel]
    np.save(N / "wt_summer_days.npy", d.values.astype("datetime64[D]"))
    np.save(N / "wt_summer.npy", out)
    df = pd.DataFrame(out, index=d)
    rows = {"EZGNR": ids.EZGNR}
    for y in YEARS:
        g = df[(df.index.year == y) & df.index.month.isin([7, 8])]
        rows[f"wt_JA_mean_{y}"] = g.mean().to_numpy(); rows[f"wt_JA_p95_{y}"] = g.quantile(0.95).to_numpy()
    pd.DataFrame(rows).round(2).to_csv(N / "wt_summary.csv", index=False)
    import geopandas as gpd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    S = pd.read_csv(N / "wt_summary.csv")
    g = gpd.read_file(ROOT / "data/Level1/catchments/ezg_all.gpkg").set_index("EZGNR").loc[S.EZGNR].reset_index()
    g = pd.concat([g, S.drop(columns="EZGNR")], axis=1); g["area"] = ids.area_km2.to_numpy(); g = g.sort_values("area", ascending=False)
    border = gpd.read_file(ROOT / "data/Level1/catchments/country.gpkg")
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.5))
    for ax, y in zip(axs, (2003, 2018)):
        g.plot(column=f"wt_JA_p95_{y}", ax=ax, cmap="inferno", vmin=6, vmax=26, legend=True, legend_kwds={"shrink": 0.6, "label": "°C"}, linewidth=0)
        border.boundary.plot(ax=ax, color="w", lw=0.5); ax.set_title(f"95th percentile of daily river temperature, July-August {y}"); ax.axis("off"); ax.set_xlim(2480000, 2840000); ax.set_ylim(1070000, 1300000)
    fig.tight_layout(); fig.savefig(ROOT / "figures/river_temperature_maps.png", dpi=120)
