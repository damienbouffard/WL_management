"""River network for the dashboard map.

Input : BAFU 'wasser-einzugsgebietsgliederung' geopackages (EZG_Gewaesser.gpkg, Gesamteinzugsgebiete.gpkg), unzipped from
        data/Level0/bafu_catchments/wasser-einzugsgebietsgliederung_2056.gpkg.zip.
Output: data/Level1/river_network.json  {"paths": [[[x_km, y_km], ...]], "cls": [0|1|2]} in LV95 km.
Each reach (VorfluterAbschnitt) carries the total upstream catchment area of its EZGNR (Gesamtflaeche, includes foreign
parts), used as a size criterion: >= 30 km2 drawn, class 0 < 300 km2, class 1 < 3000 km2, class 2 above.
(The BAFU 'mittlere Abflüsse' network was tried first: it lacks the Rhône and the Rhine main stems.)

Usage: python src/dashboard/build_river_network.py UNZIPPED_DIR
"""
import json
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]


def main(src):
    src = Path(src)
    v = gpd.read_file(src / "EZG_Gewaesser.gpkg", layer="VorfluterAbschnitt")
    b = gpd.read_file(src / "Gesamteinzugsgebiete.gpkg", layer="bodenbedeckung", ignore_geometry=True)[["EZGNR", "Gesamtflaeche"]]
    v = v.merge(b, on="EZGNR", how="left")
    v = v[(v.Gesamtflaeche >= 30)].copy()
    v["geometry"] = v.geometry.simplify(250)
    v["cls"] = pd.cut(v.Gesamtflaeche, [0, 300, 3000, 1e9], labels=[0, 1, 2]).astype(int)
    paths, cls = [], []
    for g, c in zip(v.geometry, v.cls):
        for ln in (g.geoms if hasattr(g, "geoms") else [g]):
            xy = np.asarray(ln.coords)[:, :2] / 1000
            if len(xy) >= 2:
                paths.append([[round(float(x), 1), round(float(y), 1)] for x, y in xy]); cls.append(int(c))
    out = ROOT / "data/Level1/river_network.json"
    out.write_text(json.dumps({"paths": paths, "cls": cls}, separators=(",", ":")))
    print(len(paths), "paths", out.stat().st_size // 1024, "KB", np.bincount(cls))


if __name__ == "__main__":
    main(sys.argv[1])
