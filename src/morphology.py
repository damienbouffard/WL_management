"""Lake morphology (Datalakes) -> surface area and area-vs-depth (hypsometry)."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data/Level0/datalakes"

# lake name (as in data/Level1/lakes_bafu_stations.csv) -> morphology file stems (basins are summed)
FILES = {
    "Lac Léman": ["Lake_Geneva"], "Lac de Neuchâtel": ["Lake_Neuchâtel"], "Bielersee": ["Lake_Biel"],
    "Murtensee": ["Lake_Murten"], "Thunersee": ["Lake_Thun"], "Brienzersee": ["Lake_Brienz"],
    "Vierwaldstättersee": ["Lake_Lucerne_Alpnachersee", "Lake_Lucerne_Gersauer_and_Treibbecken",
                           "Lake_Lucerne_Kreuztrichter_and_Vitznauerbecken", "Lake_Lucerne_Urnersee"],
    "Zugersee": ["Lake_Zug"], "Zürichsee": ["Upper_Lake_Zurich", "Lower_Lake_Zurich"],
    "Walensee": ["Walensee"], "Bodensee (Obersee)": ["Upper_Lake_Constance"],
    "Bodensee (Untersee)": ["Lower_Lake_Constance"], "Lago di Lugano": ["Upper_Lake_Lugano", "Lower_Lake_Lugano"],
    "Lago Maggiore": ["Lake_Maggiore"], "Sempachersee": ["Lake_Sempach"], "Hallwilersee": ["Lake_Hallwil"],
    "Baldeggersee": ["Lake_Baldegg"], "Ägerisee": ["Lake_Aegeri"], "Sarnersee": ["Lake_Sarnen"],
    "Lac de Joux": ["Lac_de_Joux"], "Silsersee": ["Lake_Sils"], "Silvaplanersee": ["Lake_Silvaplana"],
    "St. Moritzersee": ["Lake_St._Moritz"],
}


def read_basin(stem):
    """Return list of (depth_m, area_m2) from the surface down."""
    with open(D / f"{stem}_Morphology.csv", encoding="utf-8") as f:
        return [(float(r["Depth (m)"]), float(r["Area (m2)"])) for r in csv.DictReader(f)]


def surface_area_km2(lake):
    return sum(read_basin(s)[0][1] for s in FILES[lake]) / 1e6
