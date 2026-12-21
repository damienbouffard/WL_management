"""Lake water balance from BAFU daily series and Datalakes morphology.

A * dh/dt = Q_in - Q_out + (P - E) * A      (Q in m3/s, A in m2, h in m)

Without rain and evaporation, the net inflow closing the balance is
    Q_net = A * dh/dt + Q_out
and can be compared with the gauged tributaries.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DAILY = ROOT / "data/Level0/bafu/daily"


def read_station(no, parameter):
    """Daily series of one parameter ('W' level in m a.s.l., 'Q' discharge in m3/s) as a Series indexed by local date.

    The main file (data/Level0/bafu/daily) is completed with data/Level0/bafu/daily_pre2014 (1999-2013) and, last, with data/Level1/bafu_recent
    (daily refresh by src/operational/update_bafu.py), when they exist.
    """
    parts = []
    for d in (DAILY.parent / "daily_pre2014", DAILY, ROOT / "data/Level1/bafu_recent"):
        f = d / f"{no}_daily.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f, parse_dates=["timestamp_utc"])
        df = df[df["parameter"] == parameter]
        if df.empty:
            continue
        # BAFU daily timestamps mark the start of the local day (23:00 UTC the day before in winter)
        idx = df["timestamp_utc"].dt.tz_convert("Europe/Zurich").dt.tz_localize(None).dt.floor("D")
        v = pd.Series(df["value"].to_numpy(), index=idx)
        if parameter == "Q" and (df["unit"] == "l/s").any():
            v = v / 1000.0
        parts.append(v)
    if not parts:
        raise FileNotFoundError(f"{no} {parameter}")
    s = pd.concat(parts).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    s.name = f"{parameter}_{no}"
    return s


def net_inflow(level, outflow, area_m2):
    """Net inflow (m3/s) closing the balance: A dh/dt + Q_out. dh/dt is centered (day i-1 to i+1)."""
    dhdt = (level.shift(-1) - level.shift(1)) / (2 * 86400.0)
    return (area_m2 * dhdt + outflow).rename("Q_net")
