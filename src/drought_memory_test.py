"""Does long memory (180-365 d windows of water input and PET) reduce the Jul-Nov 2026 overestimate? Test protocol of q_v4_experiments (6 spatial blocks, seed 7,
training 1999-2023, scoring 2024-2026 at held-out stations). Compares V8 (current) with V8 + LONG, and V8 + LONG with a log-flow-weighted loss is not tried.
Output: data/Level2/q_v6/drought_memory_<tag>.csv  (year, variant, median volume bias %, median NSE, Jul-Nov).  Usage: python src/drought_memory_test.py [--dev]
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q_v4_experiments as E  # noqa: E402

warnings.filterwarnings("ignore")


def dev(tag="2026-12-25"):
    """Pooled check on the development protocol (8 blocks, 1999-2023): all days, all years, and the warm dry years alone."""
    feats, params = E.EXP["V8"]; rows = []
    for name, f in {"V8": feats, "V8+LONG": feats + [c for c in E.LONG if c not in feats]}.items():
        d = E.run(f, params, "dev"); d = d[d.Q > 0]
        for lab, g in [("all years", d), ("warm dry years 2003/11/15/18/22", d[d.date.dt.year.isin([2003, 2011, 2015, 2018, 2022])]), ("other years", d[~d.date.dt.year.isin([2003, 2011, 2015, 2018, 2022])])]:
            per = g.groupby("station").apply(lambda h: pd.Series(dict(nse=1 - ((h.Q - h.pred) ** 2).sum() / ((h.Q - h.Q.mean()) ** 2).sum(), nse_log=1 - ((np.log(h.Q + .01) - np.log(h.pred + .01)) ** 2).sum() / ((np.log(h.Q + .01) - np.log(h.Q + .01).mean()) ** 2).sum(), bias=100 * (h.pred.sum() / h.Q.sum() - 1))), include_groups=False)
            rows.append(dict(variant=name, period=lab, nse=per.nse.median(), nse_log=per.nse_log.median(), bias=per.bias.median())); print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(E.ROOT / f"data/Level2/q_v6/drought_memory_dev_{tag}.csv", index=False, float_format="%.3f")


def main(tag="2026-12-25"):
    feats, params = E.EXP["V8"]
    variants = {"V8": feats, "V8+LONG": feats + [c for c in E.LONG if c not in feats]}
    rows = []
    for name, f in variants.items():
        d = E.run(f, params, "test"); d = d[(d.date >= "2024-01-01") & d.date.dt.month.between(7, 11) & (d.Q > 0)]
        for y, g in d.groupby(d.date.dt.year):
            per = g.groupby("station").apply(lambda h: pd.Series(dict(bias=100 * (h.pred.sum() / h.Q.sum() - 1), nse=1 - ((h.Q - h.pred) ** 2).sum() / ((h.Q - h.Q.mean()) ** 2).sum())), include_groups=False)
            rows.append(dict(year=y, variant=name, n=len(per), bias_median=per.bias.median(), nse_median=per.nse.median(), share_abs_bias_gt30=(per.bias.abs() > 30).mean()))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(E.ROOT / f"data/Level2/q_v6/drought_memory_{tag}.csv", index=False, float_format="%.3f")


if __name__ == "__main__":
    dev() if "--dev" in sys.argv else main()
