"""Second BAFU download (new folders only, nothing in data/Level0/bafu/daily is touched).

  daily_pre2014/{no}_daily.csv : Q (and W) 1999-2013 for the stations whose main file starts in 2014
  daily_wt/{no}_wt.csv         : daily mean water temperature (WT) 1999-today, all stations of the BAFU list (empty files mark stations without WT)
Usage (from the project root): python src/download_bafu_extend.py [pre2014|wt]
"""
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from bafu_api import gql

ROOT = Path(__file__).resolve().parent.parent
B = ROOT / "data/Level0/bafu"
QUERY = """query($s:String!,$a:AWSDateTime!,$b:AWSDateTime!,$p:[String!]){water{observations{
data_1day_mean(where:{station:{no:{_eq:$s}} timestamp:{_gte:$a,_lt:$b} parameterName:{_in:$p}})
{timestamp parameterName value unitSymbol releaseState}}}}"""


def fetch(no, y0, y1, params, step=6):
    rows = []
    for y in range(y0, y1 + 1, step):
        a, b = f"{y}-01-01T00:00:00Z", f"{min(y + step, y1 + 1)}-01-01T00:00:00Z"
        rows += gql(QUERY, {"s": no, "a": a, "b": b, "p": params})["water"]["observations"]["data_1day_mean"]
        time.sleep(0.8)
    return sorted(rows, key=lambda r: (r["parameterName"], r["timestamp"]))


def write(dest, rows):
    with open(dest, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["timestamp_utc", "parameter", "value", "unit", "release_state"])
        for r in rows:
            w.writerow([r["timestamp"], r["parameterName"], r["value"], r["unitSymbol"], r["releaseState"]])


mode = sys.argv[1]
feats = json.load(open(B / "hydro_sensor_pq.geojson"))["features"]
this_year = datetime.now(timezone.utc).year
if mode == "pre2014":
    out = B / "daily_pre2014"; out.mkdir(exist_ok=True)
    for f in sorted((B / "daily").glob("*_daily.csv")):
        no = f.name.split("_")[0]
        first = pd.read_csv(f, usecols=["timestamp_utc"], nrows=1)["timestamp_utc"].iloc[0] if f.stat().st_size > 80 else None
        if first is None or first[:4] < "2000" or (out / f.name).exists():
            continue
        write(out / f.name, fetch(no, 1999, 2013, ["Q", "W"])); print(no, flush=True)
else:
    out = B / "daily_wt"; out.mkdir(exist_ok=True)
    nos = sorted({p["properties"]["key"] for p in feats})
    for no in nos:
        dest = out / f"{no}_wt.csv"
        if dest.exists():
            continue
        rows = fetch(no, 1999, this_year, ["WT"]); write(dest, rows); print(no, len(rows), flush=True)
