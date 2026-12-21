"""Physically richer forcing for the regional rain-runoff model v4, vectorised over catchments (arrays days x catchments).

Elevation-band snow and ice melt: each catchment is split into the nine hypsometric bands of ezg_all_static (area shares in %).
Air temperature of a band = catchment-mean temperature + LAPSE (mean_z - band elevation). Per band: snow fraction of precipitation by
temperature (1 below 0 C, 0 above 2 C), degree-day melt DDF_SNOW, snow store. Ice melt: the glacier proxy g = (x3000_ + 0.3 x2500_3000) / 100
(no glacier inventory is available for all catchments) is placed at 2900 m and melts at DDF_ICE where the air there is above 0 C.
Potential evapotranspiration: Oudin (2005) from temperature and extraterrestrial radiation, mm/day.
Returns arrays days x catchments: Wb (rain + snowmelt water input), swe, melt, ice (mm/d, catchment mean), pet (mm/d).
"""
import numpy as np

LAPSE = 0.0065            # K / m
DDF_SNOW, DDF_ICE = 3.0, 6.0   # mm / K / d
BAND_Z = np.array([200, 450, 750, 1050, 1350, 1750, 2250, 2750, 3300], float)
BANDS = ["x_300", "x300_600", "x600_900", "x900_1200", "x1200_1500", "x1500_2000", "x2000_2500", "x2500_3000", "x3000_"]


def re_fao(lat_deg, doy):
    phi = np.radians(lat_deg)[None, :]; doy = np.asarray(doy, float)[:, None]
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365); d = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(d), -1, 1))
    return 37.6 * dr * (ws * np.sin(phi) * np.sin(d) + np.cos(phi) * np.cos(d) * np.sin(ws))


def physics(T, P, mean_z, band_pct, lat, doy):
    nd, n = T.shape
    frac = band_pct / band_pct.sum(axis=1, keepdims=True)                       # n x 9
    dz = mean_z[:, None] - BAND_Z[None, :]                                      # n x 9
    swe_b = np.zeros((n, 9)); Wb = np.full((nd, n), np.nan, np.float32); SWE = Wb.copy(); MEL = Wb.copy(); ICE = Wb.copy()
    g = np.clip((band_pct[:, 8] + 0.3 * band_pct[:, 7]) / 100.0, 0, 1); dzg = mean_z - 2900.0
    for i in range(nd):
        t, p = T[i], P[i]
        bad = np.isnan(t) | np.isnan(p)
        tb = t[:, None] + LAPSE * dz                                            # n x 9
        fs = np.clip((2.0 - tb) / 2.0, 0, 1)
        sw = swe_b + np.where(bad[:, None], 0, p[:, None] * fs)
        melt = np.minimum(sw, DDF_SNOW * np.maximum(np.nan_to_num(tb), 0))
        swe_b = np.where(bad[:, None], swe_b, sw - melt)
        w = (p[:, None] * (1 - fs) + melt)
        Wb[i] = np.where(bad, np.nan, (frac * w).sum(1)); SWE[i] = np.where(bad, np.nan, (frac * swe_b).sum(1)); MEL[i] = np.where(bad, np.nan, (frac * melt).sum(1))
        ICE[i] = np.where(np.isnan(t), np.nan, g * DDF_ICE * np.maximum(t + LAPSE * dzg, 0))
    Re = re_fao(lat, doy)
    PET = np.where(np.isnan(T), np.nan, np.where(T + 5 > 0, Re / 2.45 * (T + 5) / 100.0, 0.0)).astype(np.float32)
    return dict(Wb=Wb, swe=SWE, melt=MEL, ice=ICE, pet=PET)


def feature_frame(index, p, t, ph):
    """Per-catchment daily features from the physics arrays (pandas Series/arrays aligned on index)."""
    import pandas as pd
    f = pd.DataFrame(index=index)
    w = pd.Series(ph["Wb"], index=index); m = pd.Series(ph["melt"], index=index); ic = pd.Series(ph["ice"], index=index); pet = pd.Series(ph["pet"], index=index)
    f["bW0"] = w; f["bswe"] = ph["swe"]
    for n in (3, 7, 14, 30, 60):
        f[f"bWsum{n}"] = w.rolling(n, min_periods=n).sum()
    for n in (7, 30):
        f[f"bmelt{n}"] = m.rolling(n, min_periods=n).sum(); f[f"ice{n}"] = ic.rolling(n, min_periods=n).sum()
    f["bWAPI97"] = w.ewm(alpha=0.03, adjust=False).mean()
    f["bWsum180"] = w.rolling(180, min_periods=180).sum(); f["bWsum365"] = w.rolling(365, min_periods=365).sum(); f["Psum180"] = p.rolling(180, min_periods=180).sum(); f["Psum365"] = p.rolling(365, min_periods=365).sum()
    f["pet"] = pet
    for n in (30, 90, 180, 365):
        f[f"petsum{n}"] = pet.rolling(n, min_periods=n).sum(); f[f"pme{n}"] = (p - pet).rolling(n, min_periods=n).sum()
    return f
