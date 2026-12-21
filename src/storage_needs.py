"""Water to store (or to release in advance) per lake and year: floods and droughts with the same water balance.

Input : data/Level2/lake_balance_daily.csv (lake_balance_all.py), data/Level1/lake_regulation_table.csv (thresholds, realistic max outflow)
FLOOD (per year, around the annual level maximum)
  h_flood  = BAFU high-water limit (third alert threshold, 'limite des hautes eaux').
  needed   = A (h_peak - h_flood)+                                  volume that had to be removed or held back
  feasible = sum over the 7 days before the peak of max(0, Qmax - Qout_obs) dt     extra outflow possible at the realistic maximum Qmax
             (pre-release is useful only within 7 days: longer forecasts are not reliable)
  deficit  = (needed - feasible)+        storage that must be provided elsewhere (upstream reservoirs, retention areas)
DROUGHT (per year, May-November)
  Qmin     = reference residual outflow: Q347 of the outflow (mean over the years of the 5th percentile of daily outflow; Lake Zürich: 30 m3/s)
  Qnet     = A dh/dt + Qout = river inflow + rain on the lake - evaporation
  need     = max over t of  integral_{May 1}^{t} (Qmin - Qnet) dt          volume missing to hold Qmin all season
  stock    = A (h(May 1) - h_low)   water available above the low-water limit (explicit values of the BAFU fact sheets only)
Outputs: data/Level2/storage_flood_by_lake_year.csv, storage_drought_by_lake_year.csv, figures/storage_needs.png
Run from the project root: python src/storage_needs.py
"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
bal = pd.read_csv(ROOT / "data/Level2/lake_balance_daily.csv", parse_dates=["date"])
reg = pd.read_csv(ROOT / "data/Level1/lake_regulation_table.csv").set_index("lake")
cl = pd.read_csv(ROOT / "data/Level1/catchments/lake_catchments.csv").set_index("lake")
NAME = {"Léman": "Léman"}  # regulation table names equal the balance names for the lakes of the table
LOW = {"Brienzersee": 562.80, "Thunersee": 557.00, "Zürichsee": 405.45, "Bielersee": 428.60}  # 'limite des basses eaux' (BAFU fact sheets)
QMIN_FIXED = {"Zürichsee": 30.0}  # m3/s held into the Limmat (WaterLevel report, 2026)
flood, drought = [], []
for lake, g in bal.groupby("lake"):
    A = cl.loc[lake, "lake_km2"] * 1e6
    g = g.set_index("date").sort_index()
    g["E_lake"] = g.E_lake.fillna(g.E_lake.groupby(g.index.dayofyear).transform("mean"))   # MeteoSwiss station files end 2026-09-30: climatology after
    g["dVdt"] = g.dVdt
    qout = g.qout_obs.copy()   # drought needs an observed outlet: the reconstructed outflow depends on the inflow model
    has_out = qout.notna().sum() > 3 * 365
    qnet = g.dVdt + qout
    q347 = qout.groupby(qout.index.year).quantile(0.05).mean() if has_out else np.nan
    qmin = QMIN_FIXED.get(lake, q347)
    for y, gy in g.groupby(g.index.year):
        if y < 2000 or gy.level_m.notna().sum() < 300:
            continue
        # flood
        if y <= 2025 and lake in reg.index and not np.isnan(reg.loc[lake, "danger4_m"]):
            hf, qmax = reg.loc[lake, "danger4_m"], reg.loc[lake, "q_realistic_max_m3s"]
            tp = gy.level_m.idxmax(); hp = gy.level_m.max()
            pre = qout.loc[tp - pd.Timedelta(days=7): tp - pd.Timedelta(days=1)]
            feas = ((qmax - pre).clip(lower=0) * 86400).sum() / 1e6
            need = max(0.0, hp - hf) * A / 1e6
            flood.append(dict(lake=lake, year=y, peak_date=tp.date(), peak_m=hp, flood_limit_m=hf, over_cm=100 * (hp - hf), needed_Mm3=need, feasible_Mm3=feas,
                              deficit_Mm3=max(0.0, need - feas), peak_after_prerelease_m=hp - feas * 1e6 / A, qout_peak=qout.get(tp, np.nan)))
        # drought, May-November
        w = gy.loc[f"{y}-05-01":f"{y}-11-30"]
        if len(w) < 150 or not has_out:
            continue
        qn, qo = qnet.loc[w.index], qout.loc[w.index]
        if qn.notna().mean() < 0.9 or w.E_lake.notna().mean() < 0.9:
            continue
        S = ((qmin - qn).fillna(0) * 86400).cumsum() / 1e6
        need = max(0.0, (S - S.cummin()).max())   # Rippl: largest rise of the cumulative deficit (a surplus earlier in the season is not counted as storage)
        h0 = w.level_m.iloc[0]
        hl = LOW.get(lake, np.nan)
        drought.append(dict(lake=lake, year=y, Qmin_m3s=qmin, mean_Qnet_m3s=qn.mean(), min_Qnet30_m3s=qn.rolling(30, min_periods=20).mean().min(), need_Mm3=need,
                            need_cm_of_lake=100 * need * 1e6 / A, stock_above_low_Mm3=(h0 - hl) * A / 1e6 if not np.isnan(hl) else np.nan,
                            E_mean_m3s=w.E_lake.mean(), E_cm=w.E_lake.sum() * 86400 / A * 100, level_min_m=w.level_m.min(), mean_outflow=qo.mean()))
F = pd.DataFrame(flood); D = pd.DataFrame(drought)
F.round(3).to_csv(ROOT / "data/Level2/storage_flood_by_lake_year.csv", index=False)
D.round(3).to_csv(ROOT / "data/Level2/storage_drought_by_lake_year.csv", index=False)
pd.set_option("display.width", 200)
print("FLOOD, years above the high-water limit:")
print(F[F.over_cm > 0].round(1)[["lake", "year", "peak_m", "over_cm", "needed_Mm3", "feasible_Mm3", "deficit_Mm3"]].to_string(index=False))
print("\nDROUGHT, worst year per lake (storage needed to hold Qmin from May to November):")
print(D.loc[D.groupby("lake").need_Mm3.idxmax()].round(1)[["lake", "year", "Qmin_m3s", "mean_Qnet_m3s", "need_Mm3", "need_cm_of_lake", "E_cm"]].to_string(index=False))
fig, ax = plt.subplots(1, 2, figsize=(14, 6))
P = D.pivot(index="year", columns="lake", values="need_cm_of_lake")
im = ax[0].imshow(P.T.clip(upper=100), aspect="auto", cmap="YlOrRd"); ax[0].set_xticks(range(len(P.index)), P.index, rotation=90, fontsize=7); ax[0].set_yticks(range(len(P.columns)), P.columns, fontsize=8)
ax[0].set_title("Drought: storage needed to hold the reference outflow\n(cm of lake level, May-Nov)"); fig.colorbar(im, ax=ax[0])
Pf = F.pivot(index="year", columns="lake", values="over_cm")
im = ax[1].imshow(Pf.T.clip(lower=-50, upper=50), aspect="auto", cmap="RdBu_r", vmin=-50, vmax=50); ax[1].set_xticks(range(len(Pf.index)), Pf.index, rotation=90, fontsize=7); ax[1].set_yticks(range(len(Pf.columns)), Pf.columns, fontsize=8)
ax[1].set_title("Flood: annual peak minus high-water limit (cm)"); fig.colorbar(im, ax=ax[1]); fig.tight_layout(); fig.savefig(ROOT / "figures/storage_needs.png", dpi=130)
