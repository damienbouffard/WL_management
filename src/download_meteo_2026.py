"""Download RhiresD and TabsD (MeteoSwiss, daily 1 km) for the current year, one file per month, from the STAC items YYYYMM-ch.
Existing files are skipped; the last (incomplete) month is not downloaded twice unless its file is removed by hand.
Run from the project root: python src/download_meteo_2026.py [YEAR]"""
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
Y = int(sys.argv[1]) if len(sys.argv) > 1 else 2026
STAC = "https://data.geo.admin.ch/api/stac/v1/collections/ch.meteoschweiz.ogd-surface-derived-grid/items/"
for m in range(1, 13):
    try:
        item = json.load(urllib.request.urlopen(f"{STAC}{Y}{m:02d}-ch", timeout=60))
    except Exception as e:
        print(Y, m, "no item", e); continue
    for name, a in item["assets"].items():
        var = name.split(".")[1].split("_")[0]
        if var not in ("rhiresd", "tabsd"):
            continue
        dest = ROOT / f"data/Level0/meteoswiss_{var}" / name
        if dest.exists():
            print("skip", name); continue
        tmp = dest.with_suffix(".part")
        with urllib.request.urlopen(a["href"], timeout=900) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.rename(dest); print("ok", name, dest.stat().st_size // 1024, "KB")
