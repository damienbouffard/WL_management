"""Learned operation of hydropower and lake outflow on the Rhone: a correction model on top of the natural-flow model.

Observed discharge = natural flow (hybrid or LightGBM, left out of training in hybrid_basins.py) x operation factor. The factor is learned
from calendar (season, day of week), the natural flow of the last days and the state of the storage lakes (BFE weekly filling of the Valais
reservoirs, known with a lag of 3 days). Training years exclude the warm dry years and 2024-2026 (the test periods of hybrid_aare.py).

Run from the project root, after `python src/hybrid_basins.py eval rhone`:  python src/hydropower_learning.py
Outputs: data/Level2/hydropower/*.csv, figures/hydropower_learning.png
"""
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from water_balance import read_station  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/Level2/hydropower"
WARM_DRY = [2003, 2011, 2015, 2018, 2022]
STATIONS = {"2009": "Rhone Porte du Scex", "2024": "Rhone Branson", "2011": "Rhone Sion", "2053": "Drance Martigny", "2606": "Rhone Geneva (lake outflow)", "2346": "Rhone Brig"}
PARAMS = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1)


def storage_state(index):
    """Valais storage (fraction of capacity), its weekly change, and Swissgrid storage production, with the lag at which they would be known."""
    s = pd.read_csv(ROOT / "data/Level0/bfe_hydro_energy/ogd17_fuellungsgrad_speicherseen.csv", parse_dates=["Datum"], index_col=0)
    fill = (s["Wallis_speicherinhalt_gwh"] / s["Wallis_max_speicherinhalt_gwh"]); fill.index = fill.index - pd.Timedelta(days=1)   # Sunday 24:00
    d = pd.DataFrame({"fill": fill, "dfill": fill.diff()}).reindex(index.union(fill.index)).ffill().reindex(index).shift(3)   # known 3 days later
    p = pd.read_csv(ROOT / "data/Level0/bfe_hydro_energy/ogd104_stromproduktion_swissgrid.csv", encoding="utf-8-sig", parse_dates=["Datum"])
    g = p[p.Energietraeger == "Speicherkraft"].set_index("Datum").Produktion_GWh
    d["storage_gen7"] = g.rolling(7, min_periods=5).mean().reindex(index).shift(2)   # available from 2015, 2 days late
    return d


def features(q_nat, index, with_gen):
    n = q_nat.reindex(index)
    f = pd.DataFrame({"q": n, "q3": n.rolling(3, min_periods=1).mean(), "q7": n.rolling(7, min_periods=1).mean(), "q30": n.rolling(30, min_periods=10).mean()}, index=index)
    f["doy_s"] = np.sin(2 * np.pi * index.dayofyear / 365.25); f["doy_c"] = np.cos(2 * np.pi * index.dayofyear / 365.25)
    f["dow"] = index.dayofweek; f["holiday"] = ((index.month == 12) & (index.day >= 24)) | ((index.month == 1) & (index.day <= 2))
    f = f.join(storage_state(index)[["fill", "dfill"] + (["storage_gen7"] if with_gen else [])])
    return f


def nse(o, m):
    return 1 - ((o - m) ** 2).sum() / ((o - o.mean()) ** 2).sum()


def scores(o, m):
    d = pd.DataFrame({"o": o, "m": m}).dropna()
    if len(d) < 200:
        return {}
    e = 0.01 * d.o.mean()
    return dict(nse=nse(d.o, d.m), nse_log=nse(np.log(d.o + e), np.log(d.m + e)), vol=100 * (d.m.mean() / d.o.mean() - 1), low=100 * (d.m.quantile(0.05) / d.o.quantile(0.05) - 1), n=len(d))


VARIANTS = {   # name: (feature columns, needs production series)
    "+ season": (["q", "q3", "q7", "q30", "doy_s", "doy_c"], False),
    "+ season + weekday": (["q", "q3", "q7", "q30", "doy_s", "doy_c", "dow", "holiday"], False),
    "+ operation (season, weekday, storage)": (["q", "q3", "q7", "q30", "doy_s", "doy_c", "dow", "holiday", "fill", "dfill"], False),
    "+ operation + production": (["q", "q3", "q7", "q30", "doy_s", "doy_c", "dow", "holiday", "fill", "dfill", "storage_gen7"], True),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    nat = pd.read_csv(ROOT / "data/Level2/hybrid/rhone_discharge.csv", index_col=0, parse_dates=True)
    idx = nat.index[nat.index >= "2000-01-01"]
    rows, preds = [], {}
    for st in STATIONS:
        obs = read_station(st, "Q").reindex(idx)
        for base_name, col in (("hybrid", st), ("LightGBM", st + "_lgb")):
            full = features(nat[col], idx, True)
            for vname, (cols, gen) in [("+ constant factor", (None, False)), *VARIANTS.items()]:
                f = full[full.index >= "2015-06-01"] if gen else full
                y = np.log(obs.reindex(f.index) + 1) - np.log(f.q + 1)
                ok = f[["q"] + ([c for c in (cols or []) if c != "holiday"])].notna().all(axis=1)
                train = ~f.index.year.isin(WARM_DRY) & (f.index.year < 2024) & y.notna() & ok
                if train.sum() < 500:
                    continue
                corr = pd.Series(np.nan, f.index)
                if cols is None:   # one factor per station: the permanent part of diversion, storage and abstraction
                    corr[ok] = np.exp(y[train].mean()) * (f.q[ok] + 1) - 1
                else:
                    m = lgb.LGBMRegressor(**PARAMS).fit(f.loc[train, cols].astype(float), y[train])
                    corr[ok] = np.exp(m.predict(f.loc[ok, cols].astype(float)) + np.log(f.q[ok] + 1)) - 1
                label = base_name + " " + vname; preds[(st, label)] = corr
                for per, mask in (("warm dry years", f.index.year.isin(WARM_DRY)), ("2024-2026", f.index.year >= 2024)):
                    r = scores(obs.reindex(f.index)[mask & ok.to_numpy()], corr[mask & ok.to_numpy()])
                    b = scores(obs.reindex(f.index)[mask & ok.to_numpy()], f.q[mask & ok.to_numpy()])
                    if r:
                        rows.append(dict(station=st, name=STATIONS[st], period=per, model=label, **r))
                        rows.append(dict(station=st, name=STATIONS[st], period=per, model=base_name + " natural (same dates)" + (" 2015+" if gen else ""), **b))
    t = pd.DataFrame(rows).drop_duplicates(["station", "period", "model"]); t.to_csv(OUT / "rhone_operation_scores.csv", index=False, float_format="%.3f")
    show = t[t.model.str.startswith("hybrid") & ~t.model.str.contains("2015\\+")].sort_values(["station", "period"])
    print(show.set_index(["station", "period", "model"])[["nse", "nse_log", "vol", "low"]].round(2).to_string())
    fig, ax = plt.subplots(2, 1, figsize=(12, 6), constrained_layout=True)
    lab = "hybrid + operation (season, weekday, storage)"
    for a, st in ((ax[0], "2606"), (ax[1], "2053")):
        o = read_station(st, "Q").reindex(idx); m = (idx >= "2024-03-01") & (idx <= "2024-06-30")
        a.plot(idx[m], o[m], "k", lw=1.1, label="observed"); a.plot(idx[m], nat[st].reindex(idx)[m], lw=1, color="#1b6ca8", label="hybrid (natural flow)")
        a.plot(idx[m], preds[(st, lab)].reindex(idx)[m], lw=1, color="#c0392b", label="hybrid + learned operation"); a.set_ylabel(f"{STATIONS[st]} (m$^3$/s)")
    ax[0].legend(frameon=False, ncol=3); fig.savefig(ROOT / "figures/hydropower_learning.png", dpi=130); plt.close(fig)
    pd.DataFrame({f"{k[0]}|{k[1]}": v for k, v in preds.items()}).to_csv(OUT / "rhone_operation_predictions.csv", float_format="%.3f")


def transfer():
    """Leave-one-gauge-out: the correction is trained on the other gauges (pooled, with catchment descriptors) and applied to the left-out gauge.
    The Rhone gauges are nested (Brig, Sion, Branson and the Drance lie inside Porte du Scex), so the test is optimistic for them; Geneva is the least nested."""
    import hybrid_aare as H
    nat = pd.read_csv(ROOT / "data/Level2/hybrid/rhone_discharge.csv", index_col=0, parse_dates=True)
    idx = nat.index[nat.index >= "2000-01-01"]; stat = ["area_km2", "mean_z", "gs", "hpn_qs", "hpn_res"]
    cols = ["q", "q3", "q7", "q30", "doy_s", "doy_c", "dow", "holiday", "fill", "dfill"] + stat
    data = {}
    for st in STATIONS:
        f = features(nat[st], idx, False)
        for c in stat:
            f[c] = H.D.loc[st, c]
        f["y"] = np.log(read_station(st, "Q").reindex(idx) + 1) - np.log(f.q + 1); f["obs"] = read_station(st, "Q").reindex(idx); f["station"] = st
        data[st] = f
    rows = []
    for out in STATIONS:
        tr = pd.concat([d for k, d in data.items() if k != out]); te = data[out]
        tr = tr[~tr.index.year.isin(WARM_DRY) & (tr.index.year < 2024) & tr.y.notna() & tr[cols].astype(float).notna().all(axis=1)]
        m = lgb.LGBMRegressor(**PARAMS).fit(tr[cols].astype(float), tr.y)
        ok = te[cols].astype(float).notna().all(axis=1); pred = pd.Series(np.nan, te.index)
        pred[ok] = np.exp(m.predict(te.loc[ok, cols].astype(float)) + np.log(te.q[ok] + 1)) - 1
        for per, mask in (("warm dry years", te.index.year.isin(WARM_DRY)), ("2024-2026", te.index.year >= 2024)):
            mk = mask & ok.to_numpy()
            for name, series in (("natural", te.q), ("transferred correction", pred)):
                r = scores(te.obs[mk], series[mk])
                if r:
                    rows.append(dict(station=out, name=STATIONS[out], period=per, model=name, **r))
    t = pd.DataFrame(rows); t.to_csv(OUT / "rhone_operation_transfer.csv", index=False, float_format="%.3f")
    print(t.pivot_table(index=["station", "model"], columns="period", values=["nse", "nse_log", "vol"]).round(2).to_string())


if __name__ == "__main__":
    transfer() if sys.argv[1:] == ["transfer"] else main()
