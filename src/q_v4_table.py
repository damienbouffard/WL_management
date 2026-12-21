"""Feature table of the regional rain-runoff model v4 (stations of domain C, 1999-2026), cached in data/Level2/q_v4/table.pkl.
v3 features (regional_features.all_features + static) plus the physical features of regional_features_v4.py.
Run from the project root: python src/q_v4_table.py"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from regional_features import all_features  # noqa: E402
from regional_features_v4 import BANDS, feature_frame, physics  # noqa: E402
from water_balance import read_station  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/Level2/q_v4"; OUT.mkdir(exist_ok=True)
if __name__ == "__main__":
    dom = pd.read_csv(ROOT / "data/Level1/station_domain.csv", dtype={"station": str}); dom = dom[dom.dom_C].copy()
    ez = pd.read_csv(ROOT / "data/Level1/catchments/ezg_all_static.csv")
    sc = gpd.read_file(ROOT / "data/Level1/catchments/station_catchments.gpkg").set_index("station")
    c = sc.geometry.centroid.loc[dom.station]; dom["lat"] = 46.951 + (c.y.to_numpy() - 1200000) / 111194.0
    rain = pd.read_csv(ROOT / "data/Level2/catchment_rain_daily.csv", index_col=0, parse_dates=True)
    T = pd.read_csv(ROOT / "data/Level2/catchment_tabs_daily.csv", index_col=0, parse_dates=True)
    SN = pd.read_csv(ROOT / "data/Level2/catchment_snow_daily.csv", dtype={"station": str}, parse_dates=["date"]); SN = {k: g.set_index("date") for k, g in SN.groupby("station")}
    idx = T.index; stn = dom.station.tolist()
    ph = physics(T[stn].to_numpy(np.float32), rain[stn].to_numpy(np.float32), dom.mean_z.to_numpy(float), dom[BANDS].to_numpy(float), dom.lat.to_numpy(float), idx.dayofyear.to_numpy())
    frames = []
    for j, r in enumerate(dom.itertuples()):
        s = r.station
        f = all_features(rain[s], T[s], SN[s]).join(feature_frame(idx, rain[s], T[s], {k: v[:, j] for k, v in ph.items()}))
        try:
            q = read_station(s, "Q")
        except FileNotFoundError:
            continue
        f["Q"] = q.reindex(f.index); f["station"] = s; f["y"] = np.sqrt(f.Q * 86.4 / r.area_km2)
        for c_ in ["area_km2", "mean_z", "mean_s", "min_z", "max_z", "AS_Siedlungsflaechen", "AS_Landwirtschaftsflaechen", "AS_bestockteFlaechen", "AS_unproduktiveFlaechen", "rain_mean_annual_mm"] + BANDS + ["x", "y_coord", "glac_frac", "karst_perc", "hp_ratio"]:
            f[c_] = getattr(r, "y" if c_ == "y_coord" else c_, np.nan) if c_ != "y_coord" else r.y
        frames.append(f.reset_index(names="date"))
    X = pd.concat(frames).rename(columns={"y_coord": "ycoord"})
    X = X.dropna(subset=["Psum90", "bWsum60", "petsum90"])   # long-memory features (180, 365 d) stay NaN in the first year: LightGBM handles NaN
    X.to_pickle(OUT / "table.pkl"); print(len(X), X.station.nunique(), "stations; with Q:", X.Q.notna().sum())
