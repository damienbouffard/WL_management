"""Static descriptors per station: BAFU catchment tables (all catchments) + CAMELS-CH attributes (gauged catchments only).

CAMELS-CH (Höge et al. 2023, Zenodo 10.5281/zenodo.15025258, data/Level0/camels_ch/camels_ch.zip) is keyed by the BAFU station number.
Its glacier, hydropower/reservoir and karst attributes are used to flag stations (glacier-fed, regulated) and to check that proxies
available for ANY catchment (hypsometry from the BAFU tables) represent the glacier cover.
Usage: python src/build_station_static.py CAMELS_UNZIPPED_DIR   (the folder that contains static_attributes/)
Output: data/Level1/station_static.csv
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
D = Path(sys.argv[1]) / "static_attributes"


def rd(name):
    return pd.read_csv(D / f"CAMELS_CH_{name}.csv", comment="#", dtype={"gauge_id": str}, encoding="latin-1")


st = pd.read_csv(ROOT / "data/Level1/catchments/station_catchments.csv", dtype={"station": str})
c = rd("glacier_attributes").merge(rd("humaninfluence_attributes"), on="gauge_id").merge(rd("hydrogeology_attributes"), on="gauge_id").merge(rd("landcover_attributes"), on="gauge_id")
c = c.merge(rd("topographic_attributes")[["gauge_id", "area", "elev_mean", "slope_mean", "flat_area_perc", "steep_area_perc"]], on="gauge_id")
c = c.merge(rd("soil_attributes")[["gauge_id", "clay_perc", "sand_perc", "silt_perc", "organic_perc"]], on="gauge_id", how="left")
c["glac_frac"] = c.glac_area / c.area
c["hp_qturb_frac"] = c.hp_qturb  # m3/s turbined capacity, compared with mean flow later
c = c.rename(columns={"gauge_id": "station", "area": "camels_area_km2"})
out = st.merge(c, on="station", how="left")
out.to_csv(ROOT / "data/Level1/station_static.csv", index=False, float_format="%.4f")
print(len(st), "stations;", out.glac_frac.notna().sum(), "with CAMELS attributes")
print(out[["glac_frac", "ice_perc", "reservoir_cap", "hp_qturb", "karst_perc"]].describe().round(3).to_string())
print(out.loc[out.glac_frac > 0.05, ["station", "label", "area_km2", "camels_area_km2", "glac_frac"]].round(3).to_string())
