"""Daily evaporation of the lakes (mm/day) from Simstrat 1 m water temperature and MeteoSwiss station data.

Bulk formula of Simstrat for the latent heat flux (Livingstone and Imboden 1989; Gill 1982 pressure correction), as in the WaterLevel
project (lake_outflow_inflow_climatology.ipynb):
    f(U) = max(4.4 + 1.82 U + 0.26 (Tw - Ta), 0)            [W m-2 hPa-1]
    es   = 6.112 exp(17.62 Tw / (243.12 + Tw)) (1.0007 + 3.46e-6 p)   [hPa]
    Qe   = f(U) (es - ea)                                    [W m-2]
    E    = Qe / (rho_w L_v), rho_w = 1000 kg m-3, L_v = 2.47e6 J kg-1   (1 W m-2 = 0.035 mm/day)
Ta, ea, U, p are daily means at the nearest MeteoSwiss station on the shore (tre200d0, pva200d0, fkl010d0, prestad0).
Uncertainty of the absolute value is about 30 % (WaterLevel report). Output: data/Level2/lake_evaporation_daily.csv (date x lake, mm/day),
data/Level2/lake_evaporation_climatology.csv (monthly mean mm/day) and the water temperature table data/Level2/lake_tw_daily.csv.
Run from the project root: python src/lake_evaporation.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_simstrat import KEYS  # noqa: E402  (the module only downloads when run as a script)

ROOT = Path(__file__).resolve().parent.parent
# lake -> MeteoSwiss station (from WaterLevel)
STATION = {"Léman": "PUY", "Brienzersee": "INT", "Thunersee": "THU", "Vierwaldstättersee": "LUZ", "Zugersee": "CHZ", "Walensee": "GLA",
           "Zürichsee": "WAE", "Bodensee Obersee": "GUT", "Bodensee Untersee": "GUT", "Sempachersee": "LUZ", "Sarnersee": "GIH",
           "Lago di Lugano": "LUG", "Lac de Neuchâtel": "NEU", "Bielersee": "CRM", "Murtensee": "PAY", "Silsersee": "SIA",
           "Silvaplanersee": "SIA", "St. Moritzersee": "SAM", "Hallwilersee": "BUS", "Baldeggersee": "LUZ", "Ägerisee": "CHZ",
           "Lauerzersee": "ALT", "Lac de Joux": "BIE", "Lago Maggiore": "OTL"}
COLS = {"tre200d0": "Ta", "pva200d0": "ea", "fkl010d0": "U", "prestad0": "p", "rre150d0": "P"}


def esat(T):
    return 6.112 * np.exp(17.62 * T / (243.12 + T))


def evaporation_mm_day(Tw, Ta, ea, U, p):
    f = np.maximum(4.4 + 1.82 * U + 0.26 * (Tw - Ta), 0)
    es = esat(Tw) * (1.0007 + 3.46e-6 * p)
    E = f * (es - ea) / (1000 * 2.47e6) * 86400 * 1000
    return E.clip(lower=-1.0, upper=12.0) if hasattr(E, 'clip') else np.clip(E, -1.0, 12.0)   # dew above -1 mm/d and foehn peaks above 12 mm/d are not credible with station (not lake) wind


def met(st):
    parts = []
    for kind in ("historical", "recent"):
        f = ROOT / f"data/Level0/meteoswiss_smn/{st.lower()}_d_{kind}.csv"
        if f.exists():
            d = pd.read_csv(f, sep=";", usecols=["reference_timestamp"] + list(COLS), dayfirst=True, na_values=["-"])
            d["date"] = pd.to_datetime(d["reference_timestamp"], format="%d.%m.%Y %H:%M"); parts.append(d.set_index("date")[list(COLS)].rename(columns=COLS))
    m = pd.concat(parts).sort_index()
    return m[~m.index.duplicated(keep="last")].apply(pd.to_numeric, errors="coerce")


if __name__ == "__main__":
    cache, E, TW = {}, {}, {}
    for lake, k in KEYS.items():
        f = ROOT / f"data/Level0/simstrat/{k}_T1m_daily.csv"
        if not f.exists():
            print("no Simstrat file for", lake); continue
        tw = pd.read_csv(f, parse_dates=["date"], index_col="date")["T"]
        st = STATION[lake]
        if st not in cache:
            cache[st] = met(st)
        m = cache[st].reindex(tw.index)
        E[lake] = evaporation_mm_day(tw, m.Ta, m.ea, m.U, m.p); TW[lake] = tw
        print(f"{lake:20s} {tw.index.min().date()}..{tw.index.max().date()}  station {st}  mean E {E[lake].mean():.2f} mm/day, {E[lake].mean() * 365.25 / 1000:.2f} m/yr, valid {E[lake].notna().mean():.0%}")
    E = pd.DataFrame(E); TW = pd.DataFrame(TW)
    E.to_csv(ROOT / "data/Level2/lake_evaporation_daily.csv", float_format="%.3f"); TW.to_csv(ROOT / "data/Level2/lake_tw_daily.csv", float_format="%.3f")
    clim = E.loc["1991":"2020"].groupby(E.loc["1991":"2020"].index.month).mean()
    clim.index.name = "month"; clim.round(3).to_csv(ROOT / "data/Level2/lake_evaporation_climatology.csv")
    print(clim.round(2).T.to_string())
