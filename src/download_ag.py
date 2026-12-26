"""Download Aargau hydrometry (HydroWeb / KiWIS) 10-min series, same format as the web export.

Endpoint (public, the one behind the 'Download' button of www.ag.ch/app/hydrometrie):
  KiWIS?service=kisters&type=queryServices&request=getTimeseriesValues&datasource=0
        &ts_id=<id>&format=csv&from=<ms>&to=<ms>
Station list and ts_id: data/Level0/ag_hydrometrie/stations_meta_2026-12-26.csv

Raw file per station and variable (never overwritten, existing files are skipped):
  data/Level0/ag_hydrometrie/{station_no}_{name}_{Q|T}_10min.csv
then daily means are written by src/ag_import.py to data/Level2/ag_hydrometrie/.

Usage (one request per year and series, 1 s pause between requests):
  python src/download_ag.py --stations FG_0347,FG_0346 --vars Q,T --start 2004-01-01
  python src/download_ag.py --owners AG --min-area 20 --vars Q,T --start 2004-01-01
Use --dry-run to list what would be downloaded. A log goes to data/Level0/ag_hydrometrie/download_log.csv.
"""
import argparse
import csv
import re
import sys
import time
import urllib.parse
import urllib.request
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).parent))
import ag_import  # noqa: E402

RAW = Path("data/Level0/ag_hydrometrie")
META = RAW / "stations_meta_2026-12-26.csv"
BASE = "https://www.ag.ch/app/hydrometrie/kiwis/KiWIS"
UA = "WL_management-research-client"
DATA_RE = re.compile(r"^\d{4}-\d\d-\d\dT")
TZ = ZoneInfo("Europe/Zurich")


def ms(d):
    return int(datetime(d.year, d.month, d.day, tzinfo=TZ).timestamp() * 1000)


def url(ts_id, d0, d1):
    q = dict(service="kisters", type="queryServices", request="getTimeseriesValues", datasource="0",
             metadata="true", md_returnfields="station_no,station_name,parametertype_name,ts_unitsymbol",
             forcecontentdisposition="true", dateformat="yyyy-MM-dd'T'HH:mm:ssXXX",
             ts_id=ts_id, format="csv", **{"from": ms(d0), "to": ms(d1)})
    return BASE + "?" + urllib.parse.urlencode(q)


def fetch(u, tries=3):
    for k in range(tries):
        try:
            req = urllib.request.Request(u, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read().decode("utf-8")
        except Exception as e:  # noqa: BLE001
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))


def years(start, end):
    y = start.year
    while y <= end.year:
        yield max(start, date(y, 1, 1)), min(end, date(y + 1, 1, 1))
        y += 1


def download(row, var, start, end, log):
    ts_id = row["ts_id_" + var]
    if not ts_id:
        return
    have = sorted(RAW.glob(f"{row['station_no']}_*_{var}_10min.csv"))
    if have:  # resumable: a station/variable already on disk is never fetched again
        print("exists, skipped:", have[0])
        return None
    header, extra, data = None, None, []
    for d0, d1 in years(start, end):
        txt = fetch(url(ts_id, d0, d1))
        lines = txt.splitlines()
        h = [x for x in lines if x.startswith("#")]
        body = [x for x in lines if not x.startswith("#")]
        n = sum(bool(DATA_RE.match(x)) for x in body)
        log.writerow([datetime.now().isoformat(timespec="seconds"), row["station_no"], var, ts_id, d0, d1, n])
        if header is None and h:
            header = h
            extra = [x for x in body if not DATA_RE.match(x) and x.strip()]
        data += [x for x in body if DATA_RE.match(x)]
        time.sleep(1.0)
    if not data or header is None:
        print("no data:", row["station_no"], var)
        return None
    meta = dict(x[1:].split(";", 1) for x in header if ";" in x)
    name = re.sub(r"\W+", "", meta.get("station_name", row["name"]))
    stem = f"{meta.get('station_no', row['station_no'])}_{name}_{var}"
    dst = RAW / f"{stem}_10min.csv"
    if dst.exists():
        print("exists, skipped:", dst)
        return dst
    data = sorted(set(data))
    header = [f"#rows;{len(data)}" if x.startswith("#rows") else x for x in header]
    dst.write_text("\n".join(header + (extra or []) + data) + "\n", encoding="utf-8")
    print("written:", dst, len(data), "rows")
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stations", help="comma list of station_no (FG_xxxx)")
    ap.add_argument("--owners", default="AG", help="comma list of owners in the meta file (AG,ZH,LU,BE)")
    ap.add_argument("--min-area", type=float, default=5.0)
    ap.add_argument("--vars", default="Q,T")
    ap.add_argument("--start", default="2004-01-01")
    ap.add_argument("--end", default=date.today().isoformat())
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    start, end = date.fromisoformat(a.start), date.fromisoformat(a.end)
    rows = list(csv.DictReader(open(META, encoding="utf-8"), delimiter=";"))
    if a.stations:
        keep = set(a.stations.split(","))
        rows = [r for r in rows if r["station_no"] in keep]
    else:
        own = set(a.owners.split(","))
        rows = [r for r in rows if r["owner"] in own and float(r["area_km2"]) >= a.min_area]
    vars_ = a.vars.split(",")
    print(len(rows), "stations,", vars_, start, "->", end)
    if a.dry_run:
        for r in rows:
            print(r["station_no"], r["name"], r["area_km2"], {v: r["ts_id_" + v] for v in vars_})
        return
    RAW.mkdir(parents=True, exist_ok=True)
    logp = RAW / "download_log.csv"
    new = not logp.exists()
    with open(logp, "a", newline="", encoding="utf-8") as lf:
        log = csv.writer(lf)
        if new:
            log.writerow(["time", "station_no", "var", "ts_id", "from", "to", "n_rows"])
        for r in rows:
            for v in vars_:
                p = download(r, v, start, end, log)
                lf.flush()
                if p:
                    ag_import.main([p])


if __name__ == "__main__":
    main()
