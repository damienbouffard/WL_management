"""Maps for the review of lake inflows > 30 km2 (data/Level2/lake_inflows/lake_inflows_review_<date>.csv, from src/lake_inflows_review.py).
One panel per lake, four per figure: lake polygon (blue), catchments of the reviewed inflows (green: discharge and temperature measured, orange: discharge only,
red: none), outlets as points with river name, number and area, river network (BAFU > 30 km2) in grey. Output: figures/lake_inflows_review_NN.png.
"""
import os, datetime, json
import geopandas as gpd, pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATE = datetime.date.today().isoformat()
RENAME = {"-": "Alpnachersee (BAFU name '-')", "nan": "Rhône reservoir below Geneva (no BAFU name)", "": "Rhône reservoir below Geneva (no BAFU name)"}
OFFS = [(4, 4), (4, -11), (-70, 6), (-70, -12), (4, 14), (-40, 18)]
COL = {"both": "#1b9e77", "q": "#d95f02", "partial": "#e6ab02", "none": "#c0392b"}

def main():
    P = pd.read_csv(os.path.join(ROOT, f"data/Level2/lake_inflows/lake_inflows_review_{DATE}.csv")).fillna({"q_station": "", "wt_station": "", "flags": ""})
    P["lake"] = P.lake.fillna("").astype(str).replace(RENAME)
    P = P.drop(columns=[c for c in ("outlet_x", "outlet_y") if c in P.columns]).merge(pd.read_csv(os.path.join(ROOT, f"data/Level2/lake_inflows/lake_inflows_{DATE}.csv"))[["EZGNR", "outlet_x", "outlet_y"]].drop_duplicates("EZGNR"), on="EZGNR")
    P["status"] = np.where(P.wt_station != "", "both", np.where(P.q_station != "", "q", np.where(P.q_status == "partial", "partial", "none")))
    E = gpd.read_file(os.path.join(ROOT, "data/Level1/catchments/ezg_all.gpkg")).set_index("EZGNR")
    L = gpd.read_file(os.path.join(ROOT, "data/Level1/catchments/lakes.gpkg"))
    L["lake"] = L.Gewaessername.fillna("").astype(str).replace(RENAME)
    # polygons without a usable name ('-', empty): keep only those within 100 m of an inflow outlet of the renamed lake
    pts = gpd.GeoDataFrame(P[["lake"]], geometry=gpd.points_from_xy(P.outlet_x, P.outlet_y), crs=2056)
    anon = L.lake.isin(RENAME.values()) | L.lake.isin(list(RENAME)); keep = ~anon
    for i in L.index[L.Gewaessername.fillna("").isin(["-", ""])]:
        near = pts[pts.distance(L.geometry[i]) < 100].lake.unique()
        if len(near): L.loc[i, "lake"] = near[0]; keep[i] = True
    L = L[keep & L.lake.isin(P.lake.unique())]
    net = json.load(open(os.path.join(ROOT, "data/Level1/river_network.json")))
    lines = [np.array(p) * 1000 for p in net["paths"]]
    order = P.groupby("lake").area_km2.size().index
    big = L.groupby("lake").area_km2.sum().reindex(order).sort_values(ascending=False).index.tolist()
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    for n in range(0, len(big), 4):
        fig, axs = plt.subplots(2, 2, figsize=(15, 13)); axs = axs.ravel()
        for ax, lake in zip(axs, big[n:n + 4]):
            lp = L[L.lake == lake]; sub = P[P.lake == lake].sort_values("area_km2", ascending=False)
            x0, y0, x1, y1 = lp.total_bounds; pad = max(9000, 0.6 * max(x1 - x0, y1 - y0))
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; h = max(x1 - x0, y1 - y0) / 2 + pad
            ax.set_xlim(cx - h, cx + h); ax.set_ylim(cy - h, cy + h); ax.set_aspect("equal")
            for r in sub.itertuples():
                gpd.GeoSeries([E.geometry[r.EZGNR]], crs=2056).plot(ax=ax, color=COL[r.status], alpha=0.18, edgecolor=COL[r.status], linewidth=0.8)
            for ln in lines:
                if ln[:, 0].max() > cx - h and ln[:, 0].min() < cx + h and ln[:, 1].max() > cy - h and ln[:, 1].min() < cy + h:
                    ax.plot(ln[:, 0], ln[:, 1], color="#888", lw=0.5, zorder=1)
            lp.plot(ax=ax, color="#7fb3e6", edgecolor="#2c6aa0", zorder=2)
            for i, r in enumerate(sub.itertuples(), 1):
                ax.scatter(r.outlet_x, r.outlet_y, s=36, color=COL[r.status], edgecolor="k", zorder=5)
                if cx - h < r.outlet_x < cx + h and cy - h < r.outlet_y < cy + h:
                    ax.annotate(f"{i} {r.river} {r.area_km2:.0f}", (r.outlet_x, r.outlet_y), xytext=OFFS[(i - 1) % len(OFFS)], textcoords="offset points", fontsize=7.5, zorder=6,
                                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
            ax.set_title(f"{lake} ({lp.area_km2.sum():.0f} km², {len(sub)} inflows > 30 km²)", fontsize=10)
            ax.set_xticks([]); ax.set_yticks([])
        for ax in axs[len(big[n:n + 4]):]: ax.axis("off")
        axs[0].legend(handles=[Line2D([], [], marker="o", ls="", color=COL[k], mec="k", label=t) for k, t in
                               [("both", "discharge and temperature measured"), ("q", "discharge only"), ("partial", "station on 20-50 % of the catchment"), ("none", "no measurement")]], loc="lower left", fontsize=8)
        fig.suptitle("Inflows of Swiss lakes with a catchment > 30 km² (label: number, river, catchment area in km²)", fontsize=11)
        fig.tight_layout(); fig.savefig(os.path.join(ROOT, f"figures/lake_inflows_review_{n // 4 + 1:02d}.png"), dpi=110); plt.close(fig)
    print(len(big), "lakes,", (len(big) + 3) // 4, "figures")

if __name__ == "__main__":
    main()
