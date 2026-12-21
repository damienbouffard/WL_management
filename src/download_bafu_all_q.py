"""Download daily discharge (and level, if any) of ALL BAFU discharge stations, from FROM_YEAR, for the regional ML.

Stations come from data/Level0/bafu/hydro_sensor_pq.geojson (BAFU station list). Existing files are skipped
(the stations already downloaded since 1970 are kept). Run from the project root: python src/download_bafu_all_q.py
"""
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

from download_bafu import fetch_station, ROOT

FROM_YEAR = 2014
OUT = ROOT / "data/Level0/bafu/daily"

feats = json.load(open(ROOT / "data/Level0/bafu/hydro_sensor_pq.geojson"))["features"]
nos = sorted({f["properties"]["key"] for f in feats if f["properties"]["metric"].startswith("discharge")})
print(len(nos), "discharge stations", flush=True)
this_year = datetime.now(timezone.utc).year
for no in nos:
    dest = OUT / f"{no}_daily.csv"
    if dest.exists():
        continue
    rows = fetch_station(no, FROM_YEAR, this_year)
    with open(dest, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp_utc", "parameter", "value", "unit", "release_state"])
        for r in rows:
            w.writerow([r["timestamp"], r["parameterName"], r["value"], r["unitSymbol"], r["releaseState"]])
    print(no, len(rows), "rows", flush=True)
