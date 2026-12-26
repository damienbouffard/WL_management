"""National forecast, second stage: station-calibrated values at gauged catchments, and a map of how unusual the forecast is.

1. Gauged catchments: the natural flow of model A (national_RUN.csv) is replaced by the station chain (calibrated, last measurement; forecast_RUN.csv) where the catchment of a
   forecast station is the catchment of the national table. New columns: q_final_m3s, source ("station chain" or "model A"), and the peak-corrected maximum qp_max for the stations.
   Lakes: a catchment that contains a forecast lake keeps model A (natural flow); the routed lake outflow is in lakes_RUN.csv.
2. Map: for every catchment the largest 5-day value of the 90th percentile of the members (p90) divided by its 99th percentile of the simulated daily flow 1999-2025 (q_sim_v7.npy).
   Ratio >= 1: a flow that occurs on less than 1 % of days, >= 1.5: well beyond. Figure figures/national_forecast_RUN.png and table data/Level2/forecast/national_RUN_summary.csv.
Run: python src/national_postprocess.py RUN   (after src/national_forecast.py and src/forecast_chain.py)"""
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import BoundaryNorm, ListedColormap  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
OUTD = ROOT / "data/Level2/forecast"


def main(run):
    n = pd.read_csv(OUTD / f"national_{run}.csv"); f = pd.read_csv(OUTD / f"forecast_{run}.csv", dtype={"station": str})
    sc = pd.read_csv(ROOT / "data/Level1/catchments/station_catchments.csv", dtype={"station": str})[["station", "EZGNR"]].drop_duplicates("EZGNR").set_index("station").EZGNR
    cols = {"ctrl": "q_ctrl", "p10": "q10", "p50": "q50", "p90": "q90", "max": "q_max"}
    st = f.assign(EZGNR=f.station.map(sc)).dropna(subset=["EZGNR"]); st["EZGNR"] = st.EZGNR.astype(int)
    rows = []
    for sc_, col in cols.items():
        t = st[["EZGNR", "date", col] + (["qp_max"] if sc_ == "max" and "qp_max" in st else [])].rename(columns={col: "q_final_m3s"}); t["scenario"] = sc_; rows.append(t)
    cal = pd.concat(rows, ignore_index=True)
    out = n.merge(cal, on=["EZGNR", "date", "scenario"], how="left"); out["source"] = np.where(out.q_final_m3s.notna(), "station chain", "model A")
    out["q_final_m3s"] = out.q_final_m3s.fillna(out.q_m3s)
    out.to_csv(OUTD / f"national_{run}_final.csv", index=False, float_format="%.3f")
    print(run, "gauged catchments replaced:", out[out.source == "station chain"].EZGNR.nunique(), "of", out.EZGNR.nunique())
    # map: p90 max over the 5 days against the 99th percentile of the simulation
    ids = pd.read_csv(ROOT / "data/Level2/national/ids.csv"); sim = np.load(ROOT / "data/Level2/national/q_sim_v7.npy", mmap_mode="r"); dts = pd.read_csv(ROOT / "data/Level2/national/dates.csv", parse_dates=[0]).iloc[:, 0]
    keep = (dts >= "1999-01-01") & (dts <= "2025-12-31"); q99 = pd.Series(np.nanpercentile(np.asarray(sim)[keep.to_numpy()], 99, axis=0), index=ids.EZGNR.to_numpy())
    p90 = out[out.scenario == "p90"].groupby("EZGNR").q_final_m3s.max(); mx = out[out.scenario == "max"].groupby("EZGNR").q_final_m3s.max()
    r = pd.DataFrame({"p90_max_m3s": p90, "max_m3s": mx, "q99_m3s": q99.reindex(p90.index)}); r["ratio_p90"] = r.p90_max_m3s / r.q99_m3s; r["ratio_max"] = r.max_m3s / r.q99_m3s
    r["area_km2"] = ids.set_index("EZGNR").area_km2.reindex(r.index); r.round(3).to_csv(OUTD / f"national_{run}_summary.csv")
    g = gpd.read_file(ROOT / "data/Level1/catchments/ezg_all.gpkg").set_index("EZGNR")[["geometry"]].join(r, how="inner").sort_values("area_km2", ascending=False)
    country = gpd.read_file(ROOT / "data/Level1/catchments/country.gpkg")
    bins = [0, 0.25, 0.5, 0.75, 1.0, 1.5, 100]; cmap = ListedColormap(["#eef3f8", "#cfe0ee", "#93c1dc", "#f2c14e", "#e07b39", "#b3261e"]); norm = BoundaryNorm(bins, cmap.N)
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)
    for a, col, title in ((ax[0], "ratio_p90", "10 % of members above this (p90)"), (ax[1], "ratio_max", "highest member")):
        country.boundary.plot(ax=a, color="#666", lw=0.6); g.plot(column=col, ax=a, cmap=cmap, norm=norm, linewidth=0); a.set_axis_off(); a.set_title(f"{title}: 5-day maximum / 99th percentile of 1999-2025", fontsize=9)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap); cb = fig.colorbar(sm, ax=ax, shrink=0.6, ticks=bins[:-1]); cb.set_label("ratio")
    fig.suptitle(f"National forecast, run {run}: natural discharge of {len(g)} catchments (share above 1.0: p90 {100 * (g.ratio_p90 >= 1).mean():.1f} %, maximum {100 * (g.ratio_max >= 1).mean():.1f} %)", fontsize=10)
    fig.savefig(ROOT / f"figures/national_forecast_{run}.png", dpi=130); plt.close(fig)
    print("share of catchments with p90 above the 99th percentile: %.1f %%, with the maximum member: %.1f %%" % (100 * (g.ratio_p90 >= 1).mean(), 100 * (g.ratio_max >= 1).mean()))


if __name__ == "__main__":
    main(sys.argv[1])
