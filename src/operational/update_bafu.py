"""Refresh the most recent BAFU daily values (W, Q) of every station already in data/Level0/bafu/daily.

Writes data/Level1/bafu_recent/{no}_daily.csv (last DAYS days, replaced at each run; Level0 stays untouched). water_balance.read_station merges
these files last, so they override older and provisional values. Provisional BAFU values are revised later: the window overlaps on purpose.
Usage (project root): python src/operational/update_bafu.py [--days 45] [--stations 2606,2009]
Needs the host www.hydrodaten.admin.ch / data.bafu.admin.ch (approved). Rate limit of the API: 500 requests per 5 minutes: one request per station.
"""
import argparse
import csv
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
from bafu_api import gql  # noqa: E402

Q = """query($s:String!,$a:AWSDateTime!,$b:AWSDateTime!){water{observations{
data_1day_mean(where:{station:{no:{_eq:$s}} timestamp:{_gte:$a,_lt:$b} parameterName:{_in:["W","Q"]}})
{timestamp parameterName value unitSymbol releaseState}}}}"""


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--days", type=int, default=45); ap.add_argument("--stations")
    a = ap.parse_args()
    out = ROOT / "data/Level1/bafu_recent"; out.mkdir(parents=True, exist_ok=True)
    nos = a.stations.split(",") if a.stations else sorted(p.name.split("_")[0] for p in (ROOT / "data/Level0/bafu/daily").glob("*_daily.csv"))
    now = datetime.now(timezone.utc)
    t0, t1 = (now - timedelta(days=a.days)).strftime("%Y-%m-%dT00:00:00Z"), (now + timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z")
    done = 0
    for no in nos:
        try:
            rows = gql(Q, {"s": no, "a": t0, "b": t1})["water"]["observations"]["data_1day_mean"]
        except Exception as e:
            print("failed", no, e); continue
        if not rows:
            continue
        with open(out / f"{no}_daily.csv", "w", newline="") as f:
            w = csv.writer(f); w.writerow(["timestamp_utc", "parameter", "value", "unit", "release_state"])
            for r in sorted(rows, key=lambda r: (r["parameterName"], r["timestamp"])):
                w.writerow([r["timestamp"], r["parameterName"], r["value"], r["unitSymbol"], r["releaseState"]])
        done += 1; time.sleep(0.7)
    print(f"{done} stations updated, window {t0[:10]} to {t1[:10]}")


if __name__ == "__main__":
    main()
