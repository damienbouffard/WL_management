"""Download of the station sheets (Fiche de station, PDF) of the Vaud stations listed in data/Level0/vhv_vaud/stations_*.csv.
Output: data/Level0/vhv_vaud/fiches/{id}_{code}_fiche.pdf (never overwritten), fiches_index_<date>.csv. Usage: python src/download_vhv_sheets.py"""
import re, html, time, datetime, urllib.request, http.cookiejar
from urllib.parse import urljoin
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://www.vhv.ch/xt_vh_718536/"
D0 = ROOT / "data/Level0/vhv_vaud"; OUT = D0 / "fiches"; OUT.mkdir(exist_ok=True)
jar = http.cookiejar.CookieJar(); op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar)); op.addheaders = [("User-Agent", "Mozilla/5.0 (research download, low rate)")]
jar.set_cookie(http.cookiejar.Cookie(0, "ck3_screen_width", "1440", None, False, "www.vhv.ch", True, False, "/", True, False, None, False, None, None, {}))


def get(url):
    time.sleep(1.5); return op.open(urljoin(BASE, url), timeout=120).read()


rows = []
for r in pd.read_csv(sorted(D0.glob("stations_*.csv"))[-1]).itertuples():
    view = get(f"station_view.php?measurement_set_id={r.id}&cfg=0&ck3_page_reloaded=1").decode("utf-8", "replace")
    links = [(h, d, re.sub(r"<[^>]+>", "", t)) for h, d, t in re.findall(r"<a[^>]*href=['\"]([^'\"]*file_db_get\.php\?document_id=(\d+)[^'\"]*)['\"][^>]*>(.*?)</a>", view, flags=re.S)]
    for href, doc, label in links:
        label = html.unescape(label).strip()
        if "iche" in label:
            f = OUT / f"{r.id}_{r.code}_fiche.pdf"
            if not f.exists(): f.write_bytes(get(urljoin("", html.unescape(href))))
            rows.append(dict(id=r.id, code=r.code, document_id=int(doc), label=label, bytes=f.stat().st_size)); break
    else:
        rows.append(dict(id=r.id, code=r.code, document_id=None, label="no sheet", bytes=0))
    print(rows[-1])
pd.DataFrame(rows).to_csv(OUT / f"fiches_index_{datetime.date.today().isoformat()}.csv", index=False)
