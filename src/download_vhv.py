"""Download of the validated daily series (discharge, water temperature) of the stations of the hydrological watch of the Canton of Vaud
(https://www.vhv.ch, Veille Hydrologique, DGE-DIRNA-EAU) that are not BAFU (OFEV) stations.

The site offers an export form for each station (export_data.php: validated data only, "valeurs journalieres"); this script posts the same form.
Requests are sequential, with a pause. Data of the site are marked "Donnees depourvues de foi publique".
Output (new raw files, never overwritten): data/Level0/vhv_vaud/{id}_{code}_{Q|T}_daily.csv, stations_<date>.csv (id, code, name, owner, lon, lat).
Usage: python src/download_vhv.py
"""
import re, html, time, datetime, urllib.request, urllib.parse, http.cookiejar
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://www.vhv.ch/xt_vh_718536/"
OUT = ROOT / "data/Level0/vhv_vaud"; OUT.mkdir(parents=True, exist_ok=True)
jar = http.cookiejar.CookieJar(); op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))
op.addheaders = [("User-Agent", "Mozilla/5.0 (research download, low rate)")]
cookie = http.cookiejar.Cookie(0, "ck3_screen_width", "1440", None, False, "www.vhv.ch", True, False, "/", True, False, None, False, None, None, {})
jar.set_cookie(cookie)


def get(url, data=None):
    time.sleep(1.5)
    req = urllib.request.Request(BASE + url, data=urllib.parse.urlencode(data).encode() if data else None)
    return op.open(req, timeout=120).read().decode("utf-8", "replace")


def main():
    lst = get("station_list.php?measurement_set_id=108&cfg=0&ck3_page_reloaded=1")
    rows = {}
    for m in re.finditer(r"<tr[^>]*>(.*?)</tr>", lst, flags=re.S):
        ms = re.search(r"measurement_set_id=(\d+)", m.group(1)); cells = [html.unescape(re.sub(r"<[^>]+>", "", c)).strip() for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", m.group(1), flags=re.S)]
        if ms and len(cells) >= 2: rows.setdefault(int(ms.group(1)), (cells[0], cells[1]))
    idx = get("index.php?ck3_page_reloaded=1")
    xy = {int(a): (float(b), float(c)) for a, b, c in re.findall(r"feature_add\((\d+), ([\d.]+), ([\d.]+),", idx)}
    st = pd.DataFrame([dict(id=i, code=c, name=n, owner=(re.findall(r"\(([^)]*)\)\s*$", n) or [""])[0], lon=xy.get(i, (None, None))[0], lat=xy.get(i, (None, None))[1]) for i, (c, n) in rows.items()])
    st = st[st.owner != "OFEV"].sort_values("code")      # BAFU stations are already in data/Level0/bafu
    st.to_csv(OUT / f"stations_{datetime.date.today().isoformat()}.csv", index=False)
    log = []
    for r in st.itertuples():
        view = get(f"station_view.php?measurement_set_id={r.id}&cfg=0&ck3_page_reloaded=1")
        form = view[view.find("<form action='export_data.php'"):]; form = form[:form.find("</form>")]
        media = {name.strip(): int(v) for v, name in re.findall(r"<option value='(\d+)'>([^<]*)", form)}
        for label, key in (("Q", "Débit"), ("T", "Température")):
            if key not in media: continue
            f = OUT / f"{r.id}_{r.code}_{label}_daily.csv"
            if f.exists(): continue
            txt = get("export_data.php", dict(year_start=1990, month_start=1, day_start=1, year_end=datetime.date.today().year, month_end=12, day_end=31, media=media[key], interval_duration=86400,
                                              operation="export_data_analyzed", measurement_set_id=r.id, export="Exporter"))
            f.write_text(txt, encoding="utf-8")
            v = pd.read_csv(f, sep=";", skiprows=1); x = pd.to_numeric(v.iloc[:, -1], errors="coerce").dropna()
            log.append(dict(id=r.id, code=r.code, param=label, n_days=len(x), first=v.loc[x.index.min(), "ISO Date"][:10] if len(x) else "", last=v.loc[x.index.max(), "ISO Date"][:10] if len(x) else ""))
            print(log[-1])
        if not any(k in media for k in ("Débit", "Température")): print(r.code, "no discharge or temperature export; options:", list(media))
    pd.DataFrame(log).to_csv(OUT / f"download_log_{datetime.date.today().isoformat()}.csv", index=False)


if __name__ == "__main__":
    main()
