"""Archive ICON-CH2-EPS forecasts (MeteoSwiss open data) before they expire: only the last 24 h of runs are online.

For one forecast run (default: the latest one available at 00 UTC or 12 UTC) and for each lead time 0..120 h, the STAC items valid at that time are listed
(data.geo.admin.ch, no key), the wanted variables (default TOT_PREC accumulated precipitation, T_2M air temperature, 2 m) and members (control and the 20
perturbed members in one GRIB2 file) are downloaded from the pre-signed links (host rgw.cscs.ch, which must be approved in the sandbox).
Files go to data/Level0/icon_ch2_eps/{run}/ ; existing files are skipped. A manifest.csv records what was fetched.
Schedule once a day (for example 04:30 local time, when the 00 UTC run is complete), see README.md. Dry run: --dry-run lists without downloading.
Usage (project root): python src/operational/archive_icon.py [--run 2026-12-20T00:00:00Z] [--vars TOT_PREC,T_2M] [--max-lead 120] [--dry-run]
"""
import argparse
import json
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
API = "https://data.geo.admin.ch/api/stac/v0.9/collections/ch.meteoschweiz.ogd-forecasting-icon-ch2/items"


def get(url, tries=4):
    for i in range(tries):
        try:
            return urllib.request.urlopen(url, timeout=120).read()
        except Exception:
            time.sleep(3 * (i + 1))
    raise RuntimeError(url)


def items_valid_at(t):
    url = f"{API}?limit=100&datetime={t:%Y-%m-%dT%H:%M:%SZ}"
    while url:
        d = json.loads(get(url))
        yield from d["features"]
        nx = [l["href"] for l in d.get("links", []) if l["rel"] == "next"]
        url = nx[0] if nx else None


def latest_run():
    d = json.loads(get(API + "?limit=1"))["features"][0]
    ref = datetime.strptime(d["properties"]["forecast:reference_datetime"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
    while ref.hour not in (0, 12):  # prefer the 00 and 12 UTC runs
        ref -= timedelta(hours=6)
    return ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run"); ap.add_argument("--vars", default="TOT_PREC,T_2M"); ap.add_argument("--max-lead", type=int, default=120); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    run = datetime.strptime(a.run, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc) if a.run else latest_run()
    want = {v.strip().upper() for v in a.vars.split(",")}
    out = ROOT / f"data/Level0/icon_ch2_eps/{run:%Y%m%d%H}"; out.mkdir(parents=True, exist_ok=True)
    n = new = 0
    for lead in range(a.max_lead + 1):
        for it in items_valid_at(run + timedelta(hours=lead)):
            p = it["properties"]
            if p["forecast:reference_datetime"] != f"{run:%Y-%m-%dT%H:%M:%SZ}" or p["forecast:variable"].upper() not in want:
                continue
            name, asset = next(iter(it["assets"].items()))
            n += 1
            dest = out / name
            if dest.exists() or a.dry_run:
                continue
            dest.write_bytes(get(asset["href"])); new += 1
            with open(out / "manifest.csv", "a") as f:
                f.write(f"{name},{p['forecast:horizon']},{p['forecast:variable']},{p['forecast:perturbed']},{datetime.now(timezone.utc).isoformat()}\n")
    print(f"run {run:%Y-%m-%d %H} UTC: {n} files wanted, {new} downloaded")


if __name__ == "__main__":
    main()
