"""Calendar descriptors of human water use: weekend, Swiss public holidays, bridge days.

Hydropower and drinking-water use follow the working week: at stations below storage plants the daily mean flow is lower on Saturday and
(more so) on Sunday and public holidays than on working days. No external package: Easter is computed with dateutil.
"""
import numpy as np
import pandas as pd
from dateutil.easter import easter


def holidays_ch(years):
    """Dates of the holidays observed in (almost) all cantons: 1 Jan, Good Friday, Easter Monday, Ascension, Whit Monday, 1 Aug, 25-26 Dec."""
    out = []
    for y in years:
        e = pd.Timestamp(easter(y))
        out += [pd.Timestamp(y, 1, 1), e - pd.Timedelta(days=2), e + pd.Timedelta(days=1), e + pd.Timedelta(days=39), e + pd.Timedelta(days=50),
                pd.Timestamp(y, 8, 1), pd.Timestamp(y, 12, 25), pd.Timestamp(y, 12, 26)]
    return pd.DatetimeIndex(out)


def calendar_frame(dates):
    """Columns: sat, sunhol (Sunday or public holiday), bridge (Friday after Ascension), wk (week of the year / 52)."""
    d = pd.DatetimeIndex(dates); hol = holidays_ch(range(d.year.min(), d.year.max() + 1))
    dow = d.dayofweek.to_numpy(); is_h = d.isin(hol)
    asc = [h for h in hol if h.month in (5, 6) and h.dayofweek == 3]
    bridge = d.isin(pd.DatetimeIndex(asc) + pd.Timedelta(days=1))
    return pd.DataFrame({"sat": ((dow == 5) & ~is_h).astype(float), "sunhol": ((dow == 6) | (is_h & (dow < 5))).astype(float), "bridge": bridge.astype(float)}, index=d)
