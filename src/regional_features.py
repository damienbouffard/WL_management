"""Feature construction shared by the regional rain-runoff scripts (same definitions as in regional_model.py)."""
import numpy as np
import pandas as pd

DDF = 3.0  # mm / deg C / day, degree-day melt factor (as in catchment_temp.py)


def snow_model(t, p):
    """Lumped degree-day snow model. t: deg C, p: mm/day (numpy arrays). Returns swe, melt, water input (mm)."""
    swe, out = 0.0, []
    for ti, pi in zip(t, p):
        if np.isnan(ti) or np.isnan(pi):
            out.append((np.nan, np.nan, np.nan)); continue
        fs = min(max((2.0 - ti) / 2.0, 0.0), 1.0)
        swe += pi * fs
        melt = min(swe, DDF * max(ti, 0.0))
        swe -= melt
        out.append((swe, melt, pi * (1 - fs) + melt))
    return pd.DataFrame(out, columns=["swe_mm", "melt_mm", "water_input_mm"])


def rain_features(p):
    f = pd.DataFrame(index=p.index)
    f["P0"] = p
    f["P1"] = p.shift(1)
    f["P2"] = p.shift(2)
    for n in (3, 7, 14, 30, 60, 90):
        f[f"Psum{n}"] = p.rolling(n, min_periods=n).sum()
    for k in (0.8, 0.9, 0.97):
        f[f"API{k}"] = p.ewm(alpha=1 - k, adjust=False).mean()
    return f


def temp_features(t, sn):
    f = pd.DataFrame(index=t.index)
    f["T0"] = t
    for n in (3, 7, 30, 90):
        f[f"Tmean{n}"] = t.rolling(n, min_periods=n).mean()
    f["swe"] = sn["swe_mm"]
    f["melt"] = sn["melt_mm"]
    w = sn["water_input_mm"]
    f["W0"] = w
    for n in (3, 7, 14, 30, 60):
        f[f"Wsum{n}"] = w.rolling(n, min_periods=n).sum()
    for k in (0.9, 0.97):
        f[f"WAPI{k}"] = w.ewm(alpha=1 - k, adjust=False).mean()
    return f


def all_features(p, t, sn):
    f = rain_features(p).join(temp_features(t, sn))
    f["doy_sin"] = np.sin(2 * np.pi * f.index.dayofyear / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * f.index.dayofyear / 365.25)
    return f
