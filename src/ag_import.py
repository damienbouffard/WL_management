"""Import Aargau hydrometry exports (HydroWeb 'tsvalues' CSV, 10-min) as raw files and daily means.

Raw files are copied (never moved) to data/Level0/ag_hydrometrie/ as
    {station_no}_{name}_{Q|T}_10min.csv   (copy of the original, unchanged)
Daily means (calendar day, local time as stamped) go to data/Level2/ag_hydrometrie/
    {station_no}_{name}_{Q|T}_daily.csv   columns: date, value, n_obs
Days are in fixed UTC+1. A day needs at least 70 % of the usual number of values per day of the series (median count: 144 at 10 min, 96 at 15 min). Run:  python src/ag_import.py temp/tsvalues*.csv
"""
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

RAW = Path("data/Level0/ag_hydrometrie")
OUT = Path("data/Level2/ag_hydrometrie")
VAR = {"Abfluss": "Q", "Wassertemperatur": "T", "Wasserstand": "H"}
MIN_FRAC = 0.7


def read_export(path):
    meta = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.startswith("#"):
                break
            k, _, v = line[1:].strip().partition(";")
            meta[k] = v
    d = pd.read_csv(path, sep=";", comment="#", header=None, names=["t", "v"],
                    skiprows=len(meta) + 1, na_values=["", "NaN"])
    offs = d.t.str[19:].value_counts()
    # stamps carry the local offset (+02:00 in summer): convert to fixed UTC+1 (winter time)
    d["t"] = (pd.to_datetime(d.t, utc=True) + pd.Timedelta(hours=1)).dt.tz_localize(None)
    return meta, d, offs


def main(paths):
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for p in map(Path, paths):
        meta, d, offs = read_export(p)
        code = VAR.get(meta["parametertype_name"], meta["parametertype_name"])
        name = re.sub(r"\W+", "", meta["station_name"])
        stem = f"{meta['station_no']}_{name}_{code}"
        dst = RAW / f"{stem}_10min.csv"
        if dst.exists():
            print("exists, skipped:", dst)
        else:
            shutil.copy2(p, dst)
        g = d.set_index("t").v.resample("D")
        daily = pd.DataFrame({"value": g.mean(), "n_obs": g.count()})
        usual = daily.n_obs[daily.n_obs > 0].median()
        daily.loc[daily.n_obs < MIN_FRAC * usual, "value"] = pd.NA
        daily.index.name = "date"
        daily.round(4).to_csv(OUT / f"{stem}_daily.csv")
        print(stem, d.t.min().date(), d.t.max().date(), "days:", int(daily.value.notna().sum()),
              "offsets:", offs.to_dict())


if __name__ == "__main__":
    main(sys.argv[1:])
