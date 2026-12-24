"""Daily archive of ICON-CH2-EPS forecasts, reduced to the catchment of every BAFU station.

MeteoSwiss keeps only the last 24 h of forecasts online (STAC collection ch.meteoschweiz.ogd-forecasting-icon-ch2, files on rgw.cscs.ch), so
the forecasts must be fetched every day. The raw files are large (about 11 MB per variable and step for the 20 perturbed members); each is
reduced at once to the mean over every station catchment and only the reduced table is kept, one file per run:
  data/Level0/icon_ch2_eps/icon-ch2-eps_YYYYMMDDHH.npz   (new files only; existing files are never overwritten)
with the arrays  <variable>  (21 members, steps, stations), steps (hours), stations, members (0 = control, then the perturbed numbers).
ICON grid points are assigned to the catchments once (data/Level1/icon_ch2_catchment_index.npz, built from the static grid file).

Usage (run from the project root, once a day, at least 4 h after the run time and within 24 h of it):
  python src/archive_icon.py                  # latest 00 UTC run, variables tot_prec and t_2m, steps 0..120 every 3 h
  python src/archive_icon.py --run 2026-12-23T00 --vars tot_prec,t_2m,td_2m,asob_s --workers 8
Schedule on the machine that stays on (cron / launchd). Needs eccodes, geopandas, pyproj, numpy.
Units are those of the GRIB files: tot_prec kg m-2 accumulated since the start of the run, t_2m K, td_2m K, asob_s W m-2 averaged since the start.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import eccodes
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
COLL = "ch.meteoschweiz.ogd-forecasting-icon-ch2"
API = "https://data.geo.admin.ch/api/stac/v1"
OUT = ROOT / "data/Level0/icon_ch2_eps"
INDEX = ROOT / "data/Level1/icon_ch2_catchment_index.npz"
INDEX_NAT = ROOT / "data/Level1/icon_ch2_national_index.npz"   # the 9130 catchments of data/Level2/national/ids.csv
UA = {"User-Agent": "Mozilla/5.0 (compatible; wl-management-archive)"}


def get(url, data=None, tries=10):
    """Downloads with retries; a broken transfer of a large file resumes from the bytes already received (HTTP Range)."""
    buf = b""
    for k in range(tries):
        try:
            h = {**UA, **({"Content-Type": "application/json"} if data else {})}
            if buf:
                h["Range"] = f"bytes={len(buf)}-"
            r = urllib.request.urlopen(urllib.request.Request(url, data=data, headers=h), timeout=120)
            if buf and r.status != 206:
                buf = b""   # the server ignored the range request: start again
            want = int(r.headers["Content-Length"]) + len(buf) if r.headers.get("Content-Length") else None
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    if want is not None and len(buf) != want:
                        raise ConnectionError(f"truncated: {len(buf)} of {want} bytes")
                    return buf
                buf += chunk
        except Exception as e:   # noqa: BLE001
            if k == tries - 1:
                raise
            print("retry", url[-60:], type(e).__name__, f"{len(buf) / 1e6:.1f} MB kept", flush=True); time.sleep(3 * (k + 1))


def grib_messages(raw):
    """Yields (perturbation number, values) of every message of a GRIB byte string."""
    p = Path("/tmp") / f"icon_{time.time_ns()}.grib2"; p.write_bytes(raw)
    try:
        with open(p, "rb") as f:
            while True:
                h = eccodes.codes_grib_new_from_file(f)
                if h is None:
                    break
                try:
                    n = eccodes.codes_get(h, "perturbationNumber") if eccodes.codes_is_defined(h, "perturbationNumber") else 0
                    yield int(n), eccodes.codes_get_array(h, "values")
                finally:
                    eccodes.codes_release(h)
    finally:
        p.unlink(missing_ok=True)


def build_index():
    """Assigns the ICON-CH2 grid points to the station catchments (a point can belong to several nested catchments)."""
    import geopandas as gpd
    from pyproj import Transformer
    col = json.loads(get(f"{API}/collections/{COLL}"))
    raw = get(col["assets"]["horizontal_constants_icon-ch2-eps.grib2"]["href"])
    lon = lat = None
    p = Path("/tmp/icon_hc.grib2"); p.write_bytes(raw)
    with open(p, "rb") as f:
        while True:
            h = eccodes.codes_grib_new_from_file(f)
            if h is None:
                break
            name = eccodes.codes_get(h, "shortName")
            if name == "tlon":
                lon = eccodes.codes_get_array(h, "values")
            elif name == "tlat":
                lat = eccodes.codes_get_array(h, "values")
            eccodes.codes_release(h)
    x, y = Transformer.from_crs(4326, 2056, always_xy=True).transform(lon, lat)
    poly = gpd.read_file(ROOT / "data/Level1/catchments/station_catchments.gpkg").to_crs(2056)
    pts = gpd.GeoDataFrame({"i": np.arange(len(x))}, geometry=gpd.points_from_xy(x, y), crs=2056)
    j = gpd.sjoin(pts, poly[["station", "geometry"]], predicate="within")
    stations = np.array(sorted(poly.station.astype(str).unique()))
    point, station = j.i.to_numpy(), np.searchsorted(stations, j.station.astype(str).to_numpy())
    small = [k for k in range(len(stations)) if not (station == k).any()]   # catchments smaller than a grid cell: nearest grid point to the catchment
    for k in small:
        g = poly[poly.station.astype(str) == stations[k]].geometry.iloc[0]
        d = pts.geometry.distance(g.representative_point()); point = np.r_[point, int(d.idxmin())]; station = np.r_[station, k]
    np.savez_compressed(INDEX, point=point, station=station, stations=stations, npoints=len(x))
    print("index:", len(point), "point-catchment pairs,", len(stations), "stations,", len(small), "small catchments use the nearest grid point")


def build_index_nat():
    """Same as build_index for the national catchment set (EZGNR of data/Level2/national/ids.csv, LV95 polygons of ezg_all.gpkg)."""
    import geopandas as gpd
    import pandas as pd
    from pyproj import Transformer
    col = json.loads(get(f"{API}/collections/{COLL}"))
    raw = get(col["assets"]["horizontal_constants_icon-ch2-eps.grib2"]["href"]); p = Path("/tmp/icon_hc_nat.grib2"); p.write_bytes(raw); lon = lat = None
    with open(p, "rb") as f:
        while True:
            h = eccodes.codes_grib_new_from_file(f)
            if h is None:
                break
            name = eccodes.codes_get(h, "shortName")
            if name == "tlon":
                lon = eccodes.codes_get_array(h, "values")
            elif name == "tlat":
                lat = eccodes.codes_get_array(h, "values")
            eccodes.codes_release(h)
    x, y = Transformer.from_crs(4326, 2056, always_xy=True).transform(lon, lat)
    ids = pd.read_csv(ROOT / "data/Level2/national/ids.csv"); poly = gpd.read_file(ROOT / "data/Level1/catchments/ezg_all.gpkg").to_crs(2056)
    poly = poly[poly.EZGNR.isin(ids.EZGNR)].set_index("EZGNR").loc[ids.EZGNR].reset_index()
    pts = gpd.GeoDataFrame({"i": np.arange(len(x))}, geometry=gpd.points_from_xy(x, y), crs=2056)
    j = gpd.sjoin(pts, poly[["EZGNR", "geometry"]].reset_index().rename(columns={"index": "k"}), predicate="within")
    point, k = j.i.to_numpy(), j.k.to_numpy(); have = set(k)
    from shapely import force_2d
    for q in range(len(poly)):
        if q not in have:
            d = pts.geometry.distance(force_2d(poly.geometry.iloc[q]).representative_point()); point = np.r_[point, int(d.idxmin())]; k = np.r_[k, q]
    np.savez_compressed(INDEX_NAT, point=point, station=k, stations=ids.EZGNR.to_numpy().astype(str), npoints=len(x))
    print("national index:", len(point), "pairs,", len(ids), "catchments")


def catchment_means(values, idx):
    """Mean of the grid values over each catchment, from the index."""
    s = np.bincount(idx["station"], weights=values[idx["point"]], minlength=len(idx["stations"]))
    n = np.bincount(idx["station"], minlength=len(idx["stations"]))
    return s / np.maximum(n, 1)


def search(ref, var, perturbed):
    """All STAC items (one per forecast step) of a variable, for the control or the perturbed members."""
    body = {"collections": [COLL], "forecast:reference_datetime": ref, "forecast:variable": var.upper(), "forecast:perturbed": perturbed, "limit": 100}
    out, url = [], f"{API}/search"
    while True:
        d = json.loads(get(url, json.dumps(body).encode()))
        out += d["features"]
        nxt = next((l for l in d["links"] if l["rel"] == "next"), None)
        if not nxt or not d["features"]:
            return out
        url = nxt["href"]
        if nxt.get("body"):
            body = {**body, **nxt["body"]} if nxt.get("merge") else nxt["body"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="reference time YYYY-MM-DDTHH (UTC); default: latest 00 UTC run")
    ap.add_argument("--vars", default="tot_prec,t_2m"); ap.add_argument("--max-step", type=int, default=120); ap.add_argument("--every", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    now = datetime.now(timezone.utc)
    run = datetime.strptime(a.run, "%Y-%m-%dT%H").replace(tzinfo=timezone.utc) if a.run else (now - timedelta(hours=4)).replace(hour=0, minute=0, second=0, microsecond=0)
    ref = run.strftime("%Y-%m-%dT%H:00:00Z"); target = OUT / f"icon-ch2-eps_{run:%Y%m%d%H}.npz"
    OUT.mkdir(parents=True, exist_ok=True)
    nat_target = OUT / f"icon-ch2-eps-national_{run:%Y%m%d%H}.npz"
    if target.exists() and nat_target.exists():
        sys.exit(f"{target.name} and its national file exist, nothing to do")
    if not INDEX.exists():
        build_index()
    failed = []; resn = {}
    if not INDEX_NAT.exists():
        build_index_nat()
    idx = np.load(INDEX); idn = np.load(INDEX_NAT); steps = list(range(0, a.max_step + 1, a.every)); ns = len(idx["stations"]); res = {}
    for var in a.vars.split(","):
        items = {}

        def refresh():   # the download links are signed and expire after about 30 minutes: ask for new ones
            for pert in (False, True):
                for it in search(ref, var, pert):
                    h = it["properties"]["forecast:horizon"]; step = int(h.split("T")[1].split("H")[0]) + 24 * int(h[1:].split("D")[0])
                    if step in steps:
                        items[(pert, step)] = list(it["assets"].values())[0]["href"]
        refresh()
        if len(items) < len(steps) * 2:
            print(f"WARNING {var}: {len(items)} of {2 * len(steps)} files online for {ref}", flush=True)

        part = OUT / f".partial_{run:%Y%m%d%H}"; part.mkdir(exist_ok=True)

        def job(k):   # a reduced file is kept, so an interrupted run resumes where it stopped
            pert, step = k; f = part / f"{var}_{int(pert)}_{step}.npz"
            if f.exists():
                z = np.load(f); return k, list(zip(z["n"], z["m"], z["nat"] if "nat" in z else [None] * len(z["n"])))
            for attempt in range(3):   # a file that does not decode (truncated transfer) is fetched again
                try:
                    return k, fetch(k)
                except Exception as e:   # noqa: BLE001
                    print("FAILED", var, k, type(e).__name__, e, flush=True); return k, None
            return k, None

        def fetch(k):
            for attempt in range(3):
                try:
                    try:
                        raw = get(items[k])
                    except urllib.error.HTTPError as e:
                        if e.code != 403:
                            raise
                        refresh(); raw = get(items[k])
                    vals = [(n, v) for n, v in grib_messages(raw)]
                    msgs = [(n, catchment_means(v, idx)) for n, v in vals]; nat = np.array([catchment_means(v, idn).astype(np.float16) for _, v in vals])
                    np.savez(part / f"{var}_{int(k[0])}_{k[1]}.npz", n=np.array([n for n, _ in vals]), m=np.array([m for _, m in msgs]), nat=nat); return [(n, m, nt) for (n, m), nt in zip(msgs, nat)]
                except eccodes.GribInternalError:
                    if attempt == 2:
                        raise
        arr = np.full((21, len(steps), ns), np.nan, np.float32); arn = np.full((21, len(steps), len(idn["stations"])), np.nan, np.float16); members = {}
        with ThreadPoolExecutor(a.workers) as ex:
            for (pert, step), msgs in ex.map(job, list(items)):
                if msgs is None:
                    failed.append((var, pert, step)); continue
                for n, m, nt in msgs:
                    slot = 0 if not pert else members.setdefault(n, len(members) + 1)
                    if slot <= 20:
                        arr[slot, steps.index(step)] = m
                        if nt is not None:
                            arn[slot, steps.index(step)] = nt
        res[var] = arr; resn[var] = arn; print(var, "done", flush=True)
    if failed:
        sys.exit(f"{len(failed)} files could not be fetched; the others are kept: run the same command again to complete the run")
    if not target.exists():   # an existing station file is never overwritten (a run archived before the national file existed only gets the national file)
        np.savez_compressed(target, steps=np.array(steps), stations=idx["stations"], members=np.array([0] + sorted(members)), run=ref, **res)
    if all(np.isfinite(v[:, :, :1].astype(float)).any() for v in resn.values()):   # national catchment means (float16), same layout
        np.savez_compressed(OUT / f"icon-ch2-eps-national_{run:%Y%m%d%H}.npz", steps=np.array(steps), catchments=idn["stations"], members=np.array([0] + sorted(members)), run=ref, **resn)
    for f in OUT.glob(f".partial_{run:%Y%m%d%H}/*"):
        f.unlink()
    (OUT / f".partial_{run:%Y%m%d%H}").rmdir(); print("wrote", target)


if __name__ == "__main__":
    main()
