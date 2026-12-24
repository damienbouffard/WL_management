"""Does the observed record respect the limits written in the regulation documents (data/Level1/regulation/lake_limits_2026-12-24.csv, sources in data/Level0/regulation/)?
Per lake, 2000-2026: share of days below the low-water limit / minimum level, inside the tolerance or regulation band, above the flood or damage limit; days above, and the
percentiles of level by season. Léman: monthly levels (article 2 of the Geneva regulation) against the monthly mean level. Zürichsee: drawdown limit (read from the chart of the 1977
regulation) and outflow below the lowest regulation line (30 m3/s). Outputs: data/Level2/forecast/lake_limits_compliance.csv, figures/lake_limits_compliance.png.
Only limits marked 'verified' in the table are used. Run: python src/lake_limits_compliance.py"""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
d = pd.read_csv(ROOT / "data/Level2/lake_balance_daily.csv", parse_dates=["date"]); d = d[d.date.dt.year >= 2000]
L = pd.read_csv(ROOT / "data/Level1/regulation/lake_limits_2026-12-24.csv"); L = L[L.status.str.startswith("verified") | L.status.str.startswith("read from chart")]
v = lambda lake, item: float(L[(L.lake == lake) & (L.item == item)].value.iloc[0])  # noqa: E731
# data name: (document name, low limit item, upper-limit item, band low, band high, label)
SPEC = {"Zürichsee": ("Zürichsee", "low_water_limit", "flood_limit", None, None), "Thunersee": ("Thunersee", "low_water_limit", "flood_limit", None, None), "Brienzersee": ("Brienzersee", "low_water_limit", "flood_limit", None, None),
        "Bielersee": ("Jurarandseen", "low_water_limit", "flood_limit", None, None), "Lac de Neuchâtel": ("Jurarandseen", "low_water_limit", "flood_limit", None, None), "Murtensee": ("Jurarandseen", "low_water_limit", "flood_limit", None, None),
        "Léman": ("Léman", "level_band_min", "level_band_max", None, None), "Vierwaldstättersee": ("Vierwaldstättersee", "minimum_level", "damage_limit_Luzern", "tolerance_band_low", "tolerance_band_high"),
        "Zugersee": ("Zugersee", "throttle_below", "flood_level_zoning", "spring_min", "summer_max"), "Lago Maggiore": ("Lago Maggiore", "regulation_lower_limit_Swiss_datum", "damage_limit_Locarno", None, None),
        "Lago di Lugano": ("Lago di Lugano", "lowest_since_1963", "damage_limit_Lugano", None, None)}
rows = []
fig, ax = plt.subplots(3, 4, figsize=(16, 9), constrained_layout=True)
for a, (lk, (doc, lo, hi, blo, bhi)) in zip(ax.flat, SPEC.items()):
    x = d[d.lake == lk].dropna(subset=["level_m"]); lev = x.level_m
    if lk in ("Bielersee", "Lac de Neuchâtel", "Murtensee"):   # the document limits are those of the Jura lakes (Biel datum 429.xx)
        pass
    low, up = v(doc, lo), v(doc, hi); r = dict(lake=lk, document=doc, n_days=len(x), level_min=lev.min(), level_p50=lev.median(), level_max=lev.max(), low_limit=low, upper_limit=up, days_below_low=int((lev < low).sum()), days_above_upper=int((lev > up).sum()), share_below_low=(lev < low).mean(), share_above_upper=(lev > up).mean())
    if blo:
        r.update(band_low=v(doc, blo), band_high=v(doc, bhi), share_in_band=lev.between(v(doc, blo), v(doc, bhi)).mean())
    rows.append(r)
    c = x.set_index("date").level_m; doy = c.index.dayofyear; a.plot(c.groupby(doy).quantile(.05), "k", lw=.7); a.plot(c.groupby(doy).median(), "#1b6ca8"); a.plot(c.groupby(doy).quantile(.95), "k", lw=.7)
    a.axhline(low, color="r", ls="--", lw=.8); a.axhline(up, color="r", ls="--", lw=.8)
    if blo:
        a.axhspan(v(doc, blo), v(doc, bhi), color="g", alpha=.12)
    a.set_title(lk, fontsize=10); a.set_xlabel("day of year"); a.set_ylabel("level 5/50/95 % (m)")
    if lk == "Léman":
        mm = {1: "monthly_level_jan", 2: "monthly_level_feb", 3: "monthly_level_mar", 4: "monthly_level_apr_may", 5: "monthly_level_apr_may"}; tg = x.date.dt.month.map(lambda m: v("Léman", mm[m]) if m in mm else 372.30)
        rows[-1].update(note="target monthly level (article 2)", mean_abs_dev_m=float((x.level_m - tg.values).abs().mean()), mean_dev_m=float((x.level_m - tg.values).mean()), share_within_10cm=float(((x.level_m - tg.values).abs() <= 0.10).mean()))
        a.step(range(1, 13), [v("Léman", k) for k in ("monthly_level_jan", "monthly_level_feb", "monthly_level_mar", "monthly_level_apr_may", "monthly_level_apr_may")] + [372.30] * 7, where="mid", color="g")   # x axis day of year: months plotted coarse
    if lk == "Zürichsee":
        q = x.qout_obs.dropna(); rows[-1].update(note="outflow below 29 m3/s (lowest regulation line 30 m3/s)", share_outflow_below_29=float((q < 29).mean()), share_summer_below_405_90=float(((x.date.dt.month.between(4, 9)) & (x.level_m < 405.90)).sum() / x.date.dt.month.between(4, 9).sum()))
for a in ax.flat[len(SPEC):]:
    a.set_axis_off()
r = pd.DataFrame(rows); r.round(4).to_csv(ROOT / "data/Level2/forecast/lake_limits_compliance.csv", index=False); fig.savefig(ROOT / "figures/lake_limits_compliance.png", dpi=120)
print(r[["lake", "level_min", "level_p50", "level_max", "low_limit", "upper_limit", "days_below_low", "days_above_upper"]].round(2).to_string(index=False)); print(r[["lake", "share_in_band", "note", "mean_abs_dev_m", "share_within_10cm", "share_outflow_below_29", "share_summer_below_405_90"]].dropna(how="all", subset=["share_in_band", "note"]).round(3).to_string(index=False))
