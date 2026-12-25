"""Drought deficit of the lakes computed from the gauged inflows only (no model).

For each natural lake, the inflows >30 km2 with a gauge on their own catchment (data/Level2/lake_inflows/lake_inflows_review_*.csv,
q_status 'measured' with a q_station) are summed day by day (days where all of them are observed).
The low-flow threshold is the Q347 of that sum (flow exceeded 347 days a year, 2000-2025) and the deficit of a hydrological year
(1 Oct - 30 Sep) is the volume missing below the threshold. The result is a lower bound of the inflow deficit of the lake:
the ungauged inflows are not in it. The share of the inflow area (inflows >30 km2) that is gauged is given for each lake.
Output: data/Level2/lake_inflows/lake_inflow_deficit_<date>.csv, lake_inflow_deficit_years_<date>.csv, figures/lake_inflow_deficit.png
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from water_balance import read_station

DATE = "2026-12-25"
rev = pd.read_csv(sorted((ROOT / "data/Level2/lake_inflows").glob("lake_inflows_review_*.csv"))[-1])
rev = rev[rev.lake_kind == "natural"]
cache = {}
def q(no):
    if no not in cache:
        try:
            cache[no] = read_station(no, "Q")
        except FileNotFoundError:
            cache[no] = None
    return cache[no]

rows, yrows = [], []
for lake, g in rev.groupby("lake"):
    tot_area = g.area_km2.sum()
    gg = g[(g.q_status == "measured") & g.q_station.notna()]
    series, used = [], []
    for _, r in gg.iterrows():
        st = str(r.q_station).split(";")[0]
        s = q(int(st))
        if s is not None:
            series.append(s.loc["1999-10-01":"2026-09-30"].rename(r.river)); used.append((r.river, r.area_km2))
    if not series:
        rows.append(dict(lake=lake, n_inflows=len(g), n_gauged=0, area_total_km2=round(tot_area), area_gauged_km2=0)); continue
    D = pd.concat(series, axis=1).dropna()
    D = D.loc["1999-10-01":"2026-09-30"]
    tot = D.sum(axis=1)
    if len(tot) < 3 * 365:
        rows.append(dict(lake=lake, n_inflows=len(g), n_gauged=len(used), area_total_km2=round(tot_area), area_gauged_km2=round(sum(a for _, a in used)), note="record < 3 years")); continue
    # hydrological years with at least 90 % of the days
    wy = tot.index.year + (tot.index.month >= 10)
    cnt = tot.groupby(wy).size()
    ok = cnt[cnt >= 330].index
    tot = tot[np.isin(wy, ok)]; wy = tot.index.year + (tot.index.month >= 10)
    q347 = tot.quantile(0.03)  # exceeded 347 d/yr
    qm = tot.mean()
    dv = ((q347 - tot).clip(lower=0) * 86400 / 1e6).groupby(wy).sum()   # Mm3 per hydrological year
    ev = ((q347 - tot).clip(lower=0) > 0).groupby(wy).sum()
    rows.append(dict(lake=lake, n_inflows=len(g), n_gauged=len(used), gauged_rivers="; ".join(u for u, _ in used),
                     area_total_km2=round(tot_area), area_gauged_km2=round(sum(a for _, a in used)),
                     area_share=round(sum(a for _, a in used) / tot_area, 2), years=len(ok),
                     q_mean_m3s=round(qm, 2), q347_m3s=round(q347, 2), q347_over_mean=round(q347 / qm, 2),
                     deficit_median_Mm3=round(dv.reindex(ok).fillna(0).median(), 2),
                     deficit_max_Mm3=round(dv.max(), 2), worst_year=int(dv.idxmax()),
                     years_with_deficit_pct=round(100 * (dv > 0).mean())))
    for y in ok:
        yrows.append(dict(lake=lake, hydro_year=int(y), deficit_Mm3=round(float(dv.get(y, 0)), 3), days_below=int(ev.get(y, 0))))
R = pd.DataFrame(rows)
out = ROOT / "data/Level2/lake_inflows"
R.to_csv(out / f"lake_inflow_deficit_{DATE}.csv", index=False)
pd.DataFrame(yrows).to_csv(out / f"lake_inflow_deficit_years_{DATE}.csv", index=False)

P = R.dropna(subset=["deficit_max_Mm3"]).sort_values("deficit_max_Mm3")
fig, ax = plt.subplots(1, 2, figsize=(11, 0.28 * len(P) + 1.5), sharey=True)
y = np.arange(len(P))
ax[0].barh(y, P.deficit_max_Mm3, color="#c0392b", label="worst year")
ax[0].barh(y, P.deficit_median_Mm3, color="#e59866", label="median year")
ax[0].set_yticks(y); ax[0].set_yticklabels(P.lake, fontsize=8); ax[0].set_xscale("symlog", linthresh=0.1)
ax[0].set_xlabel("Deficit of gauged inflows below Q347 (Mm$^3$ per hydrological year)"); ax[0].legend(fontsize=8)
ax[1].barh(y, 100 * P.area_share, color="#2e86c1"); ax[1].set_xlim(0, 100)
ax[1].set_xlabel("Share of the inflow area (>30 km$^2$) that is gauged (%)")
plt.tight_layout(); plt.savefig(ROOT / "figures/lake_inflow_deficit.png", dpi=150)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(R.drop(columns=["gauged_rivers"], errors="ignore").to_string())
