"""Download daily BAFU series (W level, Q discharge) for the stations of the lake table.

Usage: python download_bafu.py OUTPUT_DIR
Reads ../data/Level1/lakes_bafu_stations.csv (run from the src/ folder or any folder:
paths are relative to the project root). One CSV per station in OUTPUT_DIR.
Windows of 6 years keep each request below the 10 000 row limit of the API.
"""
import csv
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from bafu_api import gql, STATIONS

ROOT = Path(__file__).resolve().parent.parent
Q = """query($s:String!,$a:AWSDateTime!,$b:AWSDateTime!){water{observations{
data_1day_mean(where:{station:{no:{_eq:$s}} timestamp:{_gte:$a,_lt:$b} parameterName:{_in:["W","Q"]}})
{timestamp parameterName value unitSymbol releaseState}}}}"""


# Inflow stations not in the lake table (main tributaries used for the water balance)
# 2009 Rhône Porte du Scex (main inflow of Lac Léman); 2486 Veveyse, 2203 Grande Eau, 2432 Venoge,
# 2433 Aubonne, 2493 Promenthouse (gauged tributaries of Lac Léman)
EXTRA = ["2009", "2486", "2203", "2432", "2433", "2493"]
FIRST_YEAR = 1970  # the API holds daily data from 1970 only (coverageFrom is nominal)


def station_ids():
    nos = set(EXTRA)
    with open(ROOT / "data/Level1/lakes_bafu_stations.csv") as f:
        for r in csv.DictReader(f):
            nos.update(r["level_station_ids"].split(";"))
            if r["outflow_candidate_id"]:
                nos.add(r["outflow_candidate_id"])
    return sorted(nos)


def fetch_station(no, start_year, end_year, step=6):
    rows = []
    for y in range(start_year, end_year + 1, step):
        a = f"{y}-01-01T00:00:00Z"
        b = f"{min(y + step, end_year + 1)}-01-01T00:00:00Z"
        rows += gql(Q, {"s": no, "a": a, "b": b})["water"]["observations"]["data_1day_mean"]
        time.sleep(1)  # stay well below 500 requests / 5 min
    return sorted(rows, key=lambda r: (r["parameterName"], r["timestamp"]))


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    nos = station_ids()
    meta = {s["no"]: s for s in gql(STATIONS, {"nos": nos})["water"]["observations"]["stations"]}
    this_year = datetime.now(timezone.utc).year
    for no in nos:
        dest = out / f"{no}_daily.csv"
        if dest.exists():
            continue  # never overwrite
        first = max(FIRST_YEAR, int(meta[no]["coverageFrom"][:4]))
        rows = fetch_station(no, first, this_year)
        with open(dest, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["timestamp_utc", "parameter", "value", "unit", "release_state"])
            for r in rows:
                w.writerow([r["timestamp"], r["parameterName"], r["value"], r["unitSymbol"], r["releaseState"]])
        print(no, meta[no]["name"], len(rows), "rows", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
