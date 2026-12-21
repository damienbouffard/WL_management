"""Rivers without lakes on the Aare down to Thun: hybrid model, tree model and reconstruction from measured storage.

Reconstruction (as in no_lakes.py): Q_nolake = Q_observed + sum of A dh/dt of the upstream lakes (3-day mean), no travel time inside the
Brienz-Thun chain. It leaves out lake evaporation and rain on the lake. It is the only independent estimate of what the rivers would carry.
Hybrid: the lakes are removed, the tributary units are summed (a scenario the model was never trained for).
Tree model (A): natural flow of the whole catchment (it has no lake representation).
Needs the trained networks of hybrid_aare.py. Run from the project root: python src/hybrid_no_lakes.py
Outputs: data/Level2/hybrid/no_lakes_scores.csv, figures/hybrid_no_lakes.png
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hybrid_aare as H  # noqa: E402
import hybrid_aare_eval as E  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STATIONS = {"2457": ("Aare Ringgenberg (below Brienz)", ["Brienz"]), "2030": ("Aare Thun (below Brienz and Thun)", ["Brienz", "Thun"])}


def storage_flux(lake):
    lev, area, _ = H.LAKES[lake]
    h = H.read_station(lev, "W").reindex(H.dates).interpolate(limit=5)
    return (area * (h.shift(-1) - h.shift(1)) / (2 * 86400)).rolling(3, center=True, min_periods=2).mean()


def annual(q, mask=None):
    """Mean annual maximum and mean annual 7-day minimum, calendar years with at least 350 days."""
    d = q.dropna(); d = d[(d.index >= "2000-01-01") & (d.index <= "2025-12-31")]
    if mask is not None:
        d = d[mask(d.index)]
    g = d.groupby(d.index.year); ok = g.size() >= 350 if mask is None else g.size() >= 0
    mx = g.max()[ok].mean(); mn = d.rolling(7).mean().groupby(d.index.year).min()[ok].mean()
    return mx, mn


def main():
    train_st = H.training_stations()
    units = sorted(set(E.LAKE_UNITS + list(E.TARGETS) + train_st))
    q, _, _ = E.run_hybrid(units, train_st)
    rules = E.fit_rules()
    q_with, _ = E.semi_distributed(q, rules)
    q_brienz_in = q[H.UNITS_BRIENZ].sum(axis=1); q_thun_in = q_brienz_in + q[H.UNITS_THUN].sum(axis=1)
    hyb_nolake = {"2457": q_brienz_in, "2030": q_thun_in}
    lumped = {s: q[s] for s in STATIONS}
    gbm = E.run_lgb(E.train_lgb(train_st), list(STATIONS))
    rows, series = [], {}
    for s, (label, lakes) in STATIONS.items():
        obs = H.read_station(s, "Q").reindex(H.dates)
        rec = obs + sum(storage_flux(l) for l in lakes)
        est = {"observed (with lakes)": obs, "reconstruction": rec, "hybrid, lakes removed": hyb_nolake[s], "hybrid, lumped catchment": lumped[s],
               "tree model A (natural flow)": gbm[s], "hybrid with lakes": q_with[s]}
        series[s] = est
        for per, mask in (("2000-2025", None), ("warm dry years", lambda i: i.year.isin(H.WARM_DRY))):
            ref_mx, ref_mn = annual(est["observed (with lakes)"], mask)
            for name, x in est.items():
                mx, mn = annual(x, mask)
                d = pd.DataFrame({"r": rec, "x": x}).dropna(); d = d[(d.index >= "2000-01-01") & (d.index <= "2025-12-31")]
                if mask is not None:
                    d = d[mask(d.index)]
                nse = 1 - ((d.r - d.x) ** 2).sum() / ((d.r - d.r.mean()) ** 2).sum()
                rows.append(dict(station=s, period=per, estimate=name, flood_vs_observed_pct=100 * (mx / ref_mx - 1), low7_vs_observed_pct=100 * (mn / ref_mn - 1),
                                 nse_vs_reconstruction=nse))
    t = pd.DataFrame(rows); t.to_csv(H.OUT / "no_lakes_scores.csv", index=False, float_format="%.3f")
    print(t.round(2).to_string(index=False))
    figure(series)


def figure(series):
    fig, ax = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
    colors = {"observed (with lakes)": "k", "reconstruction": "#2a7f3f", "hybrid, lakes removed": "#1b6ca8", "tree model A (natural flow)": "#d1700f"}
    for k, s in enumerate(STATIONS):
        est = series[s]
        for name, c in colors.items():
            d = est[name].dropna(); d = d[(d.index >= "2000-01-01") & (d.index <= "2025-12-31")]
            ax[0, k].plot(d.groupby(d.index.year).max(), color=c, marker="o", ms=3, lw=1, label=name)
            ax[1, k].plot(d.rolling(7).mean().groupby(d.index.year).min(), color=c, marker="o", ms=3, lw=1)
        ax[0, k].set_title(STATIONS[s][0]); ax[0, k].set_ylabel("annual maximum (m$^3$/s)"); ax[1, k].set_ylabel("annual 7-day minimum (m$^3$/s)")
    ax[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Without the lakes: reconstruction from measured storage, hybrid model and tree model")
    fig.savefig(H.ROOT / "figures/hybrid_no_lakes.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
