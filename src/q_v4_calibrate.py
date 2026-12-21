"""Stage 2 of the regional rain-runoff model v4: local calibration and assimilation at a gauged station.

Stage 1 (regional LightGBM) leaves a station-specific bias (runoff ratio of the basin, precipitation undercatch, groundwater exchange, karst
losses): correlation of the volume bias with the observed runoff ratio is -0.65 and it explains half of the remaining error. With a history of
discharge the bias is learned in log space on the calibration years only:
    log(Q + e) = log(pred + e) + a0 + sum_k (a_k sin(k w doy) + b_k cos(k w doy)) + c (log(pred + e) - mean)
(ridge regression, e = 1 % of the calibration mean discharge). Assimilation: when the last measurement is known, the log residual is carried
forward with an AR(1) decay rho**lag.
"""
import numpy as np
import pandas as pd

from calendar_features import calendar_frame


def _design(d, lp, pm, harm, slope, cal=False):
    w = 2 * np.pi * d.date.dt.dayofyear.to_numpy() / 365.25
    cols = [np.ones(len(d))]
    for k in range(1, harm + 1):
        cols += [np.sin(k * w), np.cos(k * w)]
    if slope:
        cols.append(lp - pm)
    if cal:   # working-week cycle of human use, with a winter/summer modulation (hydropower is used mostly in winter)
        c = calendar_frame(d.date.to_numpy()); wc = np.cos(w)
        cols += [c.sat.to_numpy(), c.sunhol.to_numpy(), c.sat.to_numpy() * wc, c.sunhol.to_numpy() * wc, c.bridge.to_numpy()]
    return np.column_stack(cols)


def calibrate(d, cal_end, harm=2, slope=True, lam=10.0, min_days=1095, all_dates=False, cal=False):
    out = []
    for s, g in d.groupby("station"):
        tr = g[(g.date <= cal_end) & g.Q.notna()]; te = g if all_dates else g[g.date > cal_end]
        if len(tr) < min_days or len(te) == 0:
            continue
        e = 0.01 * tr.Q.mean(); lp_tr = np.log(tr.pred.to_numpy() + e); pm = lp_tr.mean()
        A = _design(tr, lp_tr, pm, harm, slope, cal); r = np.log(tr.Q.to_numpy() + e) - lp_tr
        pen = lam * np.eye(A.shape[1]); pen[0, 0] = 0
        beta = np.linalg.solve(A.T @ A + pen * len(tr) / 1000, A.T @ r)
        te = te.copy(); lp = np.log(te.pred.to_numpy() + e); te["eps"] = e
        te["cal"] = np.maximum(np.exp(lp + _design(te, lp, pm, harm, slope, cal) @ beta) - e, 0); out.append(te)
    return pd.concat(out)


def assimilate(d, col, rho, lag):
    """Carry the log residual observed `lag` days earlier: needs columns Q, eps, `col`."""
    d = d.sort_values(["station", "date"]).copy()
    r = np.log(d.Q + d.eps) - np.log(d[col] + d.eps)
    d["nc"] = np.maximum(np.exp(np.log(d[col] + d.eps) + (rho ** lag) * r.groupby(d.station).shift(lag)) - d.eps, 0)
    return d
