"""Download the BAFU return-period sheets (PDF) of every station and parse them.

Flood sheet  (Hochwasserstatistik/{no}hq.pdf): table of the discharge for T = 2, 10, 30, 100, 300 years with 95 % interval, and the largest annual maxima
             (date, discharge, estimated return period).
Low-flow sheet (Niedrigwasserstatistik/{no}nq.pdf): same for the annual minimum of the 7-day mean (NM7Q).
Station numbers come from the shapefiles in data/Level0/bafu_stats (HQStat, NQStat attribute tables; the unzipped copies are read from a scratch folder given as
argument). PDFs go to data/Level0/bafu_stats/pdf_hq and pdf_nq (new files only, existing ones are skipped). Outputs (Level1):
data/Level1/return_periods.csv  (station, kind, T, q, q_lo, q_hi, period of record)  and  data/Level1/top_events_official.csv (station, kind, date, q, T_est).
Run: python src/download_return_periods.py UNZIPPED_HQ_DIR UNZIPPED_NQ_DIR
"""
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import pandas as pd
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://www.hydrodaten.admin.ch/documents"


def fetch(job):
    kind, no = job
    folder = "Hochwasserstatistik" if kind == "hq" else "Niedrigwasserstatistik"
    dest = ROOT / f"data/Level0/bafu_stats/pdf_{kind}/{no}{kind}.pdf"
    if dest.exists() and dest.stat().st_size > 5000:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    for i in range(4):
        try:
            dest.write_bytes(urllib.request.urlopen(f"{BASE}/{folder}/{no}{kind}.pdf", timeout=60).read()); return
        except Exception:
            time.sleep(3 * (i + 1))
    print("failed", kind, no, flush=True)


NUM = r"(-?\d+(?:\.\d+)?)"


def parse(kind, no):
    f = ROOT / f"data/Level0/bafu_stats/pdf_{kind}/{no}{kind}.pdf"
    if not f.exists():
        return [], []
    t = PdfReader(f).pages[0].extract_text()
    period = re.search(r"(\d{4})\s*[-–]\s*(\d{4})\s*\((\d+)\s*[Aa]ns?\)|(\d{4})\s*[-–]\s*(\d{4})\s*\((\d+)\s*[Jj]ahre", t)
    rp = []
    for m in re.finditer(rf"^(2|10|30|100|300) {NUM} {NUM} - {NUM}\s*$", t, re.M):
        T, q, a, b = int(m[1]), float(m[2]), float(m[3]), float(m[4])
        rp.append(dict(station=no, kind=kind, T=T, q=q, q_lo=min(a, b), q_hi=max(a, b), period=period.group(0) if period else ""))
    ev = []
    for m in re.finditer(rf"^(\d{{2}}\.\d{{2}}\.\d{{4}}) {NUM}(?: (>?\d+))?\s*$", t, re.M):
        ev.append(dict(station=no, kind=kind, date=pd.to_datetime(m[1], format="%d.%m.%Y").date(), q=float(m[2]), T_est=m[3] or ""))
    return rp, ev


def main():
    hq = gpd.read_file(next(Path(sys.argv[1]).rglob("*.shp")))["EDV"].astype(int).astype(str).tolist()
    nq = gpd.read_file(next(Path(sys.argv[2]).rglob("*.shp")))["EDVNR"].astype(int).astype(str).tolist()
    jobs = [("hq", n) for n in hq] + [("nq", n) for n in nq]
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(fetch, jobs))
    R, E = [], []
    for k, n in jobs:
        a, b = parse(k, n); R += a; E += b
    pd.DataFrame(R).to_csv(ROOT / "data/Level1/return_periods.csv", index=False)
    pd.DataFrame(E).to_csv(ROOT / "data/Level1/top_events_official.csv", index=False)
    r = pd.DataFrame(R)
    print(len(jobs), "sheets;", r.groupby("kind").station.nunique().to_dict(), "stations with a return-period table;", len(E), "listed events")


if __name__ == "__main__":
    main()
