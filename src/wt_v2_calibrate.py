"""Stage 2 of the river-temperature model v2: local calibration of the regional model at a gauged station.

The regional model (stage 1) predicts a station that it has not seen (spatial CV). Most of its remaining summer error is a stable,
station-specific, seasonal offset (shading, springs, reservoir releases). With a history of measurements the offset is learned as a
seasonal harmonic regression of the stage-1 residual, optionally with a slope on the stage-1 prediction (damped or amplified response):
    WT = pred + a0 + sum_k (a_k sin(k w doy) + b_k cos(k w doy)) [+ c (pred - mean pred)]
fitted by ridge regression on the calibration years only and applied to later years. An autoregressive nowcast of the last residual
(decay rho per day, one global value) can be added when yesterday's measurement is known.
"""
import numpy as np
import pandas as pd


def design(d, harm, slope, pm):
    w = 2 * np.pi * d.date.dt.dayofyear.to_numpy() / 365.25
    cols = [np.ones(len(d))]
    for k in range(1, harm + 1):
        cols += [np.sin(k * w), np.cos(k * w)]
    if slope:
        cols.append(d.pred.to_numpy() - pm)
    return np.column_stack(cols)


def calibrate(d, cal_end, harm=1, slope=False, lam=10.0, min_days=730, all_dates=False):
    """d: station, date, WT, pred. Returns d with 'cal' = calibrated prediction for dates after cal_end (NaN elsewhere or if history too short)."""
    out = []
    for s, g in d.groupby("station"):
        tr = g[(g.date <= cal_end) & g.WT.notna()]; te = g if all_dates else g[g.date > cal_end]
        if len(tr) < min_days or len(te) == 0:
            continue
        pm = tr.pred.mean(); A = design(tr, harm, slope, pm); r = (tr.WT - tr.pred).to_numpy()
        pen = lam * np.eye(A.shape[1]); pen[0, 0] = 0
        beta = np.linalg.solve(A.T @ A + pen * len(tr) / 1000, A.T @ r)
        te = te.copy(); te["cal"] = te.pred + design(te, harm, slope, pm) @ beta; out.append(te)
    return pd.concat(out)


def ar_nowcast(d, col, rho, lag=1):
    """Add rho^lag times the residual observed `lag` days earlier (needs WT on that day)."""
    d = d.sort_values(["station", "date"]).copy()
    res = d.WT - d[col]; d["nc"] = d[col] + (rho ** lag) * res.groupby(d.station).shift(lag)
    return d
