"""What would rivers look like without the lakes? (side experiment)

Discharge: from measurements. A lake releases Q_out while it receives Q_in, and A dh/dt = Q_in - Q_out. Without the lake the river
downstream would carry Q_in, so   Q_nolake(station, t) = Q_observed(station, t) + sum over upstream lakes of A dh/dt (t - travel time).
Not included: lake evaporation and rain on the lake, channel attenuation in place of the lake, the existence of Lake Constance.
Lakes are regulated, so the result is the effect of the lakes AS OPERATED today.
Temperature: statistical counterfactual. The national model is applied with its lake descriptors removed (python src/national_wt_v3.py
--no-lakes first). It shows what the model associates with an upstream lake, not a physical simulation.
Outputs: figures/no_lakes_discharge.png, no_lakes_extremes.png, no_lakes_temperature.png, no_lakes_temperature_map.png,
data/Level2/no_lakes_stations.csv. Run from the project root: python src/no_lakes.py
"""
import json
import warnings
from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
D, N, FIG = ROOT / "data/Level2/dashboard_v2", ROOT / "data/Level2/national", ROOT / "figures"
DAYS = pd.date_range("1999-01-01", "2026-12-19")        # as in dashboard/build_dashboard_data.py

sites = {r["id"]: r for r in json.load(open(D / "sites.json"))["rows"]}
sysd = {r["id"]: r for r in json.load(open(D / "sys.json"))["rows"]}
val = lambda v: json.loads(v) if isinstance(v, str) else v
PORT = ["L_Murtensee", "L_LacdeNeuchâtel", "L_Bielersee"]      # one reservoir
# lake -> (next lake downstream, travel time in days)
NEXT = {"L_Walensee": ("L_Zürichsee", 1), "L_Sarnersee": ("L_Vierwaldstättersee", 1), "L_LagodiLugano": ("L_LagoMaggiore", 2),
        "L_Ägerisee": ("L_Zugersee", 1), "L_Baldeggersee": ("L_Hallwilersee", 1), "L_Brienzersee": ("L_Thunersee", 0),
        "L_Thunersee": ("L_Bielersee", 2)}


def storage_flux(lake):
    """A dh/dt in m3/s (positive while the lake fills), 3-day mean."""
    ids = PORT if lake == "L_Bielersee" else [lake]
    tot = 0
    for i in ids:
        h = pd.Series(val(sysd[i]["level"]), index=DAYS, dtype=float).interpolate(limit=5)
        tot = tot + sites[i]["area"] * 1e6 * (h.shift(-1) - h.shift(1)) / (2 * 86400)
    return tot.rolling(3, center=True, min_periods=2).mean()


def upstream(station):
    """{lake: travel time to the station}, following the chain of lakes upward."""
    out = {c["lake"]: c["lag"] for c in val(sites[station].get("ctl") or [])}
    changed = True
    while changed:
        changed = False
        for lake, (nxt, lag) in NEXT.items():
            if nxt in out and lake not in out and lake in sysd:
                out[lake] = out[nxt] + lag; changed = True
    return out


STATIONS = {"2135": "Aare, Bern", "2063": "Aare, Murgenthal", "2018": "Reuss, Mellingen", "2243": "Limmat, Baden",
            "2174": "Rhône, Chancy", "2167": "Tresa, Ponte Tresa"}
series, rows = {}, []
for st, name in STATIONS.items():
    ups = upstream(st)
    q = pd.Series(val(sysd[st]["q"]), index=DAYS, dtype=float)
    add = sum(storage_flux(lk).shift(lag) for lk, lag in ups.items())
    nl = (q + add).clip(lower=0)
    d = pd.DataFrame({"with": q.where(nl.notna()), "without": nl.where(q.notna())}).loc[:"2025-12-31"].dropna()
    series[st] = d
    ym = d.resample("YE").max(); low = d.rolling(7).mean().resample("YE").min()
    rows.append(dict(station=st, name=name, lakes=";".join(k[2:] for k in ups), years=len(ym), flood_with=ym["with"].mean(), flood_without=ym["without"].mean(),
                     low7_with=low["with"].median(), low7_without=low["without"].median()))
R = pd.DataFrame(rows)
R["flood_change_pct"] = 100 * (R.flood_without / R.flood_with - 1); R["low_change_pct"] = 100 * (R.low7_without / R.low7_with - 1)
R.to_csv(ROOT / "data/Level2/no_lakes_stations.csv", index=False, float_format="%.2f")
print(R.to_string(index=False))

C_W, C_N = "#1f5f99", "#d9691e"
fig, axs = plt.subplots(len(STATIONS), 2, figsize=(12, 2.1 * len(STATIONS)), squeeze=False)
for i, (st, name) in enumerate(STATIONS.items()):
    for ax, (a, b, title) in zip(axs[i], [("2005-07-15", "2005-09-30", "flood of August 2005"), ("2018-06-01", "2018-11-30", "drought of 2018")]):
        d = series[st].loc[a:b]
        ax.plot(d.index, d["without"], color=C_N, lw=1, label="without lakes (reconstructed)"); ax.plot(d.index, d["with"], color=C_W, lw=1.4, label="observed")
        ax.set_title(f"{name}: {title}", fontsize=8.5); ax.tick_params(labelsize=7); ax.set_ylabel("m³/s", fontsize=7)
axs[0, 0].legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(FIG / "no_lakes_discharge.png", dpi=140); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, col, title in zip(axs, ["flood_change_pct", "low_change_pct"], ["Mean annual maximum (flood)", "Annual 7-day minimum, median (low flow)"]):
    ax.barh(R["name"], R[col], color=C_N); ax.axvline(0, color="#444", lw=0.8); ax.invert_yaxis(); ax.set_title(title, fontsize=9)
    ax.set_xlabel("change without lakes, %", fontsize=8); ax.tick_params(labelsize=8)
fig.tight_layout(); fig.savefig(FIG / "no_lakes_extremes.png", dpi=140); plt.close(fig)

# ---------- temperature
ids = pd.read_csv(N / "ids.csv"); col = {int(e): i for i, e in enumerate(ids.EZGNR)}
td = pd.DatetimeIndex(pd.read_csv(N / "wt_v3n_dates.csv").date)
W = np.load(N / "wt_v3n.npy"); X = np.load(N / "wt_v3n_nolakes.npy")
static = pd.read_csv(ROOT / "data/Level1/station_static.csv", dtype={"station": str}).drop_duplicates("station").set_index("station")
TST = {"2030": "Aare, Thun", "2152": "Reuss, Luzern", "2099": "Limmat, Zürich", "2029": "Aare, Brügg", "2018": "Reuss, Mellingen", "2174": "Rhône, Chancy"}
year = (td >= "2025-01-01") & (td <= "2025-12-31")
fig, axs = plt.subplots(2, 3, figsize=(12, 6), sharex=True, sharey=True)
for ax, (st, name) in zip(axs.ravel(), TST.items()):
    j = col[int(static.EZGNR[st])]
    for arr, c, lab in ((W, C_W, "with lakes"), (X, C_N, "lake descriptors removed")):
        ax.plot(td[year], pd.Series(arr[:, j], index=td)[year].rolling(7, min_periods=1).mean(), color=c, lw=1.2, label=lab)
    ax.set_title(name, fontsize=9); ax.tick_params(labelsize=7)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
axs[0, 0].legend(fontsize=7, frameon=False); axs[0, 0].set_ylabel("°C", fontsize=8); axs[1, 0].set_ylabel("°C", fontsize=8)
fig.suptitle("Modelled water temperature, 2025 (statistical counterfactual)", fontsize=10); fig.tight_layout()
fig.savefig(FIG / "no_lakes_temperature.png", dpi=140); plt.close(fig)

jja = (td >= "2025-06-01") & (td <= "2025-08-31"); djf = (td >= "2024-12-01") & (td <= "2025-02-28")
country = gpd.read_file(ROOT / "data/Level1/catchments/country.gpkg")
country = country.set_geometry(country.geometry.scale(0.001, 0.001, origin=(0, 0)))          # km, like the reach paths
reaches = json.load(open(D / "rivers.json"))["rows"]                                          # written by dashboard/build_rivers.py
fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
cmap, norm = plt.get_cmap("RdBu_r"), matplotlib.colors.Normalize(-5, 5)
for ax, sel, title in zip(axs, [jja, djf], ["Summer 2025 (June to August)", "Winter 2024/25 (December to February)"]):
    diff = pd.Series(np.nanmean(X[sel] - W[sel], axis=0), index=ids.EZGNR)
    country.boundary.plot(ax=ax, color="#666", lw=0.6)
    for r in sorted(reaches, key=lambda r: r["a"]):
        v = diff.get(r["id"], np.nan); lw = 0.6 if r["a"] < 300 else 1.3 if r["a"] < 3000 else 2.2
        for path in val(r["p"]):
            xy = np.array(path)
            ax.plot(xy[:, 0], xy[:, 1], color=cmap(norm(v)) if np.isfinite(v) else "#cccccc", lw=lw if np.isfinite(v) else 0.4)
    ax.set_title(title, fontsize=10); ax.axis("off"); ax.set_aspect("equal")
fig.colorbar(matplotlib.cm.ScalarMappable(norm, cmap), ax=axs, label="without minus with lakes, °C", shrink=0.7)
fig.suptitle("Rivers below a lake: change of modelled water temperature when the lake is removed (grey: no upstream lake)", fontsize=10)
fig.savefig(FIG / "no_lakes_temperature_map.png", dpi=150); plt.close(fig)
for label, sel in (("JJA", jja), ("DJF", djf)):
    d = np.nanmean(X[sel] - W[sel], axis=0); d = d[np.isfinite(d)]
    print(label, "catchments:", len(d), "median change %.2f" % np.median(d), "5-95 %% %.2f %.2f" % (np.percentile(d, 5), np.percentile(d, 95)))
