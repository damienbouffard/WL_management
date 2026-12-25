"""Why does the regional model overestimate low flows in dry years? Test of the year-blind protocol.

The headline cross-validation of the regional model (q_v5) leaves stations out but keeps every year in training, so a dry year such as 2018 is known from the
neighbouring stations. A new dry year (2026) is not. Here, for each test year, the model (features V8, spatial blocks as in q_v4_experiments dev mode, 8 KMeans blocks,
seed 0) is trained (a) with all years and (b) without that year, and scored on that year at the stations of the held-out block, July to November.
Output: data/Level2/q_v6/drought_bias_<tag>.csv (year, protocol, station-median volume bias %, median NSE, median NSE of log flow, share of low-flow days overestimated).
Usage: python src/drought_bias_test.py [years ...] [--long]   (default 2003 2018 2022 2012)
"""
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q_v4_experiments as E  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = E.ROOT
OUT = ROOT / "data/Level2/q_v6"; OUT.mkdir(exist_ok=True)


def nse(o, p):
    return 1 - ((o - p) ** 2).sum() / ((o - o.mean()) ** 2).sum()


def main(years, tag="2026-12-25", long_memory=False):
    feats, params = E.EXP["V8"]
    if long_memory:
        feats = feats + [c for c in E.LONG if c not in feats]; tag += "_long"   # long-memory features (180 and 365 days)
    d = E.X[E.X.Q.notna() & (E.X.date <= "2023-12-31")].copy()
    st = d.drop_duplicates("station").set_index("station")[["x", "ycoord"]]
    blk = pd.Series(KMeans(8, n_init=10, random_state=0).fit_predict(st), index=st.index); d["block"] = d.station.map(blk)
    d["yr"] = d.date.dt.year
    thin = d.date.dt.dayofyear % E.STRIDE == 0
    rows = []
    for y in years:
        te_all = (d.yr == y) & d.date.dt.month.between(7, 11)
        for proto in (("year left out",) if long_memory else ("all years", "year left out")):
            d["pred"] = np.nan
            for b in sorted(d.block.unique()):
                tr = thin & (d.block != b) & ((d.yr != y) if proto == "year left out" else True)
                te = te_all & (d.block == b)
                m = lgb.LGBMRegressor(**params).fit(d.loc[tr, feats], d.loc[tr, "y"])
                d.loc[te, "pred"] = np.clip(m.predict(d.loc[te, feats]), 0, None) ** 2 * d.loc[te, "area_km2"] / 86.4
            g = d[te_all & d.pred.notna() & (d.Q > 0)]
            q25 = d[(d.yr != y) & d.Q.notna()].groupby("station").Q.quantile(0.25)
            per = g.groupby("station").apply(lambda h: pd.Series(dict(bias=100 * (h.pred.sum() / h.Q.sum() - 1), nse=nse(h.Q, h.pred),
                                                                        nse_log=nse(np.log(h.Q + 0.01), np.log(h.pred + 0.01)),
                                                                        low_over=100 * (h.pred.sum() / h.Q.sum() - 1) if False else np.nan)), include_groups=False)
            gl = g[g.Q < g.station.map(q25)]
            lowb = gl.groupby("station").apply(lambda h: 100 * (h.pred.sum() / h.Q.sum() - 1), include_groups=False)
            rows.append(dict(year=y, protocol=proto, n_stations=len(per), bias_median=per.bias.median(), nse_median=per.nse.median(), nse_log_median=per.nse_log.median(),
                             bias_lowdays_median=lowb.median(), obs_over_normal=(g.groupby("station").Q.mean() / d[(d.yr != y)].groupby("station").Q.mean()).median()))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(OUT / f"drought_bias_{tag}.csv", index=False, float_format="%.3f")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main([int(a) for a in args] or [2003, 2018, 2022, 2012], long_memory="--long" in sys.argv)
