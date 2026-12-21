"""Daily Simstrat water temperature at 1 m depth, all year, for the lakes of the analysis (Alplakes API, Eawag).

Mapping lake -> Simstrat key from the WaterLevel project (lake_outflow_inflow_climatology.ipynb). One CSV per lake in
data/Level0/simstrat/{key}_T1m_daily.csv (date, T). Existing files are skipped (delete one to refresh it). The model run also contains
the forecast of the next days. Ten-year requests, four lakes at a time.
Run from the project root: python src/download_simstrat.py
"""
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/Level0/simstrat"
KEYS = {"Léman": "geneva", "Brienzersee": "brienz", "Thunersee": "thun", "Vierwaldstättersee": "lucernekreuztrichterandvitznauerbecken",
        "Zugersee": "zug", "Walensee": "walensee", "Zürichsee": "lowerzurich", "Bodensee Obersee": "upperconstance", "Bodensee Untersee": "lowerconstance",
        "Sempachersee": "sempach", "Sarnersee": "sarnen", "Lago di Lugano": "upperlugano", "Lac de Neuchâtel": "neuchatel", "Bielersee": "biel",
        "Murtensee": "murten", "Silsersee": "sils", "Silvaplanersee": "silvaplana", "St. Moritzersee": "stmoritz", "Hallwilersee": "hallwil",
        "Baldeggersee": "baldegg", "Ägerisee": "aegeri", "Lauerzersee": "lauerz", "Lac de Joux": "joux", "Lago Maggiore": "maggiore"}
URL = "https://alplakes-api.eawag.ch/simulations/1d/point/simstrat/{k}/{a}/{b}/1?resample=daily&variables=T"
META_URL = "https://alplakes-api.eawag.ch/simulations/1d/metadata"


def fetch_chunk(k, a, b):
    err = None
    for attempt in range(6):
        try:
            j = json.load(urllib.request.urlopen(URL.format(k=k, a=a, b=b), timeout=300))
            t = pd.to_datetime(j["time"])
            t = (t.tz_convert(None) if t.tz is not None else t).normalize()
            return pd.Series(j["variables"]["T"]["data"], index=pd.DatetimeIndex(t, name="date"), dtype=float)
        except Exception as e:
            err = e
            time.sleep(5 * (attempt + 1))
    print("FAILED", k, a, b, err, flush=True)
    return pd.Series(dtype=float, index=pd.DatetimeIndex([], name="date"))


def one_lake(item, meta):
    lake, k = item
    first = max(1981, int(meta[k]["start_date"][:4]))
    this = date.today().year
    parts = [fetch_chunk(k, f"{y}01010000", f"{min(y + 9, this)}12312300") for y in range(first, this + 1, 10)]
    s = pd.concat(parts).sort_index()
    s = s[~s.index.duplicated(keep="last")]
    if len(s):
        s.rename("T").to_csv(OUT / f"{k}_T1m_daily.csv", float_format="%.3f")
        print(lake, k, s.index.min().date(), s.index.max().date(), len(s), flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {m["name"]: m for m in json.load(urllib.request.urlopen(META_URL, timeout=120))[0]["lakes"]}
    todo = []
    for lake, k in KEYS.items():
        if k not in meta:
            print("no Simstrat lake", k)
        elif not (OUT / f"{k}_T1m_daily.csv").exists():
            todo.append((lake, k))
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda it: one_lake(it, meta), todo))


if __name__ == "__main__":
    main()
