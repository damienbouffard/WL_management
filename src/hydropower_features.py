"""Hydropower descriptors per catchment from BFE data (Level0/bfe_hydropower: WASTA hydropower plants 2025, dams under federal supervision).

For every catchment of data/Level1/catchments/ezg_all.gpkg (total upstream area): plants whose location (power house) lies inside it and
reservoirs (dam locations) inside it.
 hp_qturb_m3s : sum of the maximum turbine flow Q = P_turbine / (rho g H eta), eta = 0.88, in m3/s (plants in operation, fall height known)
 hp_storage_qturb_m3s : the same for storage plants (types t3, t4) only
 hp_n          : number of plants
 res_vol_Mm3   : sum of the impounded volume of reservoirs
Output: data/Level1/catchments/hydropower_features.csv (EZGNR + columns above; per-area ratios are computed by the users).
Run from the project root: python src/hydropower_features.py
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio

ROOT = Path(__file__).resolve().parent.parent
S = ROOT / "data/Level0/bfe_hydropower"
if __name__ == "__main__":
    h = pyogrio.read_dataframe(S / "statistik-wasserkraftanlagen_2056.gpkg", layer="HydropowerPlant")
    t = pyogrio.read_dataframe(S / "statistik-wasserkraftanlagen_2056.gpkg", layer="TechnicalSpecification")[["hydropowerPlantR", "PerformanceTurbineMaximum", "OperationalStatusCode", "FallHeight"]]
    h = h.merge(t.rename(columns={"hydropowerPlantR": "WASTANumber", "FallHeight": "FH"}), on="WASTANumber", how="left")
    h["H"] = h.FH.fillna(h.FallHeight)
    h = h[(h.OperationalStatusCode.isin(["os1", "os3", "os5"])) & (h.H > 5) & (h.PerformanceTurbineMaximum > 0) & h.geometry.notna()].copy()
    h["q"] = h.PerformanceTurbineMaximum * 1e6 / (1000 * 9.81 * h.H * 0.88)
    h["qs"] = np.where(h.TypeCode.isin(["t3", "t4"]), h.q, 0.0)
    r = pyogrio.read_dataframe(S / "stauanlagen-bundesaufsicht_2056.gpkg", layer="Reservoir")
    fac = pyogrio.read_dataframe(S / "stauanlagen-bundesaufsicht_2056.gpkg", layer="Dam")[["facilityR2", "geometry"]].drop_duplicates("facilityR2").rename(columns={"facilityR2": "facilityR3"})
    r = gpd.GeoDataFrame(r.drop(columns="geometry").merge(fac, on="facilityR3", how="left"), geometry="geometry", crs=2056)
    r = r[r.geometry.notna() & r.ImpoundmentVolume.notna()]
    ez = gpd.read_file(ROOT / "data/Level1/catchments/ezg_all.gpkg")[["EZGNR", "geometry"]]
    j = gpd.sjoin(h[["q", "qs", "geometry"]], ez, predicate="within").groupby("EZGNR").agg(hp_qturb_m3s=("q", "sum"), hp_storage_qturb_m3s=("qs", "sum"), hp_n=("q", "size"))
    k = gpd.sjoin(r[["ImpoundmentVolume", "geometry"]], ez, predicate="within").groupby("EZGNR").agg(res_vol_Mm3=("ImpoundmentVolume", "sum"))
    out = ez[["EZGNR"]].merge(j, on="EZGNR", how="left").merge(k, on="EZGNR", how="left").fillna(0)
    out.to_csv(ROOT / "data/Level1/catchments/hydropower_features.csv", index=False, float_format="%.4f")
    print(len(h), "plants;", len(r), "reservoirs;", (out.hp_n > 0).sum(), "catchments with plants;", r.ImpoundmentVolume.sum().round(0), "Mm3 total")
