"""Modelled discharge and temperature on every river reach (>= 30 km2 catchment) for the last RECENT days.

Inputs : BAFU reaches (EZG_Gewaesser.gpkg, VorfluterAbschnitt; path of the unzipped folder as argument), national model outputs
         q_sim_v7.npy (natural discharge, m3/s; model A with the Vaud and Aargau-service stations) and wt_v6n.npy (water temperature, deg C; model C with the same stations) of data/Level2/national.
Output : data/Level2/dashboard_v2/rivers.json, one row per reach: id (EZGNR), n (name), a (km2), p (path in LV95 km), t, q, r (strings, one
         character per day: t = round(2*T) ; q = round(12*(log10 Q + 3)) ; r = anomaly of Q against the median of the same day of year 1999-2025,
         round(8*(log2 ratio + 3)) clamped to 0..48; the code point is 48 + value; '~' = no value).
"""
import json
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]; N = ROOT / "data/Level2/national"
RECENT = 150


def ch(a):
    return "".join("~" if not np.isfinite(v) else chr(48 + int(v)) for v in a)


if __name__ == "__main__":
    src = Path(sys.argv[1])
    v = gpd.read_file(src / "EZG_Gewaesser.gpkg", layer="VorfluterAbschnitt")
    b = gpd.read_file(src / "Gesamteinzugsgebiete.gpkg", layer="bodenbedeckung", ignore_geometry=True)[["EZGNR", "Gesamtflaeche"]]
    v = v.merge(b, on="EZGNR", how="left"); v = v[v.Gesamtflaeche >= 30].copy(); v["geometry"] = v.geometry.simplify(250)
    ids = pd.read_csv(N / "ids.csv"); col = {int(e): i for i, e in enumerate(ids.EZGNR)}
    dates = pd.DatetimeIndex(pd.read_csv(N / "dates.csv")["date"]); Q = np.load(N / "q_sim_v7.npy", mmap_mode="r")
    T = np.load(N / "wt_v6n.npy", mmap_mode="r"); td = pd.DatetimeIndex(pd.read_csv(N / "wt_v3n_dates.csv")["date"])
    END = pd.Timestamp("2026-12-19"); days = pd.date_range(END - pd.Timedelta(days=RECENT - 1), END)
    qi = np.array([dates.get_loc(d) if d in dates else -1 for d in days]); ti = np.array([td.get_loc(d) if d in td else -1 for d in days])
    clim = (dates >= "1999-01-01") & (dates <= "2025-12-31"); doy = dates.dayofyear
    U = pd.read_csv(N / "uncertainty.csv").set_index("EZGNR").q_pct   # src/reach_uncertainty.py
    rows, miss = [], 0
    for r in v.itertuples():
        j = col.get(int(r.EZGNR))
        if j is None:
            miss += 1; continue
        q = np.asarray(Q[:, j], dtype=float); qs = pd.Series(q, index=dates)
        med = qs[clim].groupby(doy[clim]).median(); qd = np.where(qi >= 0, q[np.maximum(qi, 0)], np.nan); m = med.reindex(doy[qi]).to_numpy()
        lq = np.where(qd > 0, np.log10(np.maximum(qd, 1e-4)), np.nan); rr = np.log2(np.maximum(qd, 1e-4) / np.maximum(m, 1e-4))
        tt = np.where(ti >= 0, np.asarray(T[:, j], dtype=float)[np.maximum(ti, 0)], np.nan)
        paths = []
        for ln in (r.geometry.geoms if hasattr(r.geometry, "geoms") else [r.geometry]):
            xy = np.asarray(ln.coords)[:, :2] / 1000
            if len(xy) >= 2:
                paths.append([[round(float(x), 1), round(float(y), 1)] for x, y in xy])
        nm = (r.Gewaessername if isinstance(r.Gewaessername, str) else "").split("|")[0].strip()
        rows.append(dict(id=int(r.EZGNR), u=int(round(U.get(int(r.EZGNR), -1))), n=nm, a=round(float(r.Gesamtflaeche), 1), p=json.dumps(paths, separators=(",", ":")),
                         t=ch(np.clip(np.round(tt * 2), 0, 79)), q=ch(np.clip(np.round(12 * (lq + 3)), 0, 79)), r=ch(np.clip(np.round(8 * (rr + 3)), 0, 48))))
    out = ROOT / "data/Level2/dashboard_v2/rivers.json"; out.write_text(json.dumps({"rows": rows}, separators=(",", ":")))
    print(len(rows), "reaches;", miss, "without model;", out.stat().st_size // 1024, "KB")
