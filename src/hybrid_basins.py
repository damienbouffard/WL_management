"""Second and third test of the hybrid model (physics + learned parameters): the Reuss down to Lake Lucerne and the Rhone down to Lake Geneva.

Same design as the Aare test (hybrid_aare.py, hybrid_aare_eval.py): every station connected to the target gauge is left out of training,
the warm dry years are left out for all stations, and a LightGBM model (features V8) is trained on the same stations and years.
The lake is routed by water balance with an outflow rule fitted on the training years.

Run from the project root (needs PyTorch):
  python src/hybrid_basins.py train reuss SEED     (seeds 0 1 2; the same for rhone)
  python src/hybrid_basins.py eval reuss
Outputs: data/Level2/hybrid/{basin}_*.csv, figures/hybrid_{basin}.png
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from scipy.optimize import lsq_linear

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hybrid_aare as H  # noqa: E402
import hybrid_aare_eval as E  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# lake: level station, area (m2, Datalakes), outflow gauge; inflow: gauges directly upstream of the lake (the rest of the lake catchment is a local unit)
BASINS = {
    "reuss": dict(
        target="2152", title="Reuss down to Lake Lucerne", lake="Lucerne", level="2207", area=116.0e6,
        inflow=["2056", "2481", "2102", "2084"], local="loc_lucerne",
        gauges={"2056": "Reuss Seedorf", "2481": "Engelberger Aa Buochs", "2102": "Sarneraa Sarnen", "2084": "Muota Ingenbohl", "2152": "Reuss Luzern (lake outflow)"},
        glacier_gauges=["2087", "2056", "2481"], plot_year=[2003, 2018, 2022, 2024]),
    # below: gauges whose water joins the river below the lake (the target gauge sees lake outflow + these); not routed through the lake
    "limmat": dict(
        target="2099", title="Limmat down to Zurich (Linth, Lake Zurich, Sihl)", lake="Zurich", level="2209", area=88.3e6,
        inflow=["2104"], below=["2176"], local="loc_zurich",
        gauges={"2372": "Linth Mollis", "2426": "Seez Mels", "2104": "Linth Weesen (Walensee outflow)", "2176": "Sihl Zurich", "2099": "Limmat Zurich (lake outflow + Sihl)"},
        glacier_gauges=["2372", "2426"], plot_year=[2003, 2018, 2022, 2024]),
    # no lake: southern Alps (Ticino, Maggia, Verzasca); a regional test without lake routing
    "ticino": dict(
        target="2020", title="Ticino to Bellinzona, Maggia, Verzasca (southern Alps)", lake=None, level=None, area=None, inflow=[], local=None,
        gauges={"2020": "Ticino Bellinzona", "2368": "Maggia Solduno", "2605": "Verzasca Lavertezzo", "2086": "Brenno Loderio", "2420": "Moesa Lumino", "2494": "Ticino Pollegio", "2167": "Tresa Ponte Tresa"},
        glacier_gauges=["2020", "2368"], plot_year=[2003, 2018, 2022, 2024]),
    # no lake: Alpine Rhine down to Diepoldsau (Bodensee and the Austrian tributaries below are not part of the test)
    "rhine": dict(
        target="2473", title="Alpine Rhine to Diepoldsau", lake=None, level=None, area=None, inflow=[], local=None,
        gauges={"2473": "Rhein Diepoldsau", "2602": "Rhein Domat/Ems", "2387": "Hinterrhein Fuerstenau", "2033": "Vorderrhein Ilanz", "2141": "Albula Tiefencastel", "2150": "Landquart Felsenbach",
                "2185": "Plessur Chur", "2498": "Glenner Castrisch", "2355": "Landwasser Davos"},
        glacier_gauges=["2473", "2387", "2033", "2150"], plot_year=[2003, 2018, 2022, 2024]),
    "rhone": dict(
        target="2606", title="Rhone down to Lake Geneva", lake="Geneva", level="2028", area=582.2e6,
        inflow=["2009", "2432", "2433", "2493", "2486"], local="loc_leman",
        gauges={"2346": "Rhone Brig", "2011": "Rhone Sion", "2024": "Rhone Branson", "2053": "Drance Martigny", "2009": "Rhone Porte du Scex", "2606": "Rhone Geneve (lake outflow)"},
        glacier_gauges=["2346", "2011", "2024", "2009"], plot_year=[2003, 2018, 2022, 2024]),
}


def _national_blocks(k=4, seed=7):
    """Joint national test: the stations of the dataset are split into k spatial blocks (KMeans on the coordinates); basin natbN leaves block N out of training and scores it."""
    from sklearn.cluster import KMeans
    xy = pd.read_csv(H.ROOT / "data/Level1/catchments/station_catchments.csv", dtype={"station": str}).drop_duplicates("station").set_index("station")[["x", "y"]]
    ids = [s for s in sorted(H.X[H.X.Q.notna()].station.unique()) if s in H.D.index and s in H.rain.columns and s in xy.index]; st = xy.loc[ids]
    lab = pd.Series(KMeans(k, n_init=10, random_state=seed).fit_predict(st), index=st.index)
    for i in range(k):
        g = sorted(lab[lab == i].index); H.HELD[f"natb{i}"] = set(g)
        gl = [s for s in g if float(H.D.loc[s, "gs"] * H.D.loc[s, "area_km2"]) >= 3.0]
        BASINS[f"natb{i}"] = dict(target=f"natb{i}", title=f"National test, spatial block {i} ({len(g)} stations)", lake=None, level=None, area=None, inflow=[], local=None, gauges={s: s for s in g}, glacier_gauges=gl, plot_year=[2018, 2022])


_national_blocks()
H.HELD["natall"] = set(); BASINS["natall"] = dict(target="natall", title="National, all stations", lake=None, level=None, area=None, inflow=[], local=None, gauges={}, glacier_gauges=[], plot_year=[2018])   # final training for src/hybrid_national.py


def setup(b):
    """Adds the local unit (catchment area of the outflow gauge not covered by the inflow gauges) and returns the basin configuration."""
    c = BASINS[b]
    if c["local"] is None:
        c["units"] = list(c["gauges"]); return c
    if c["local"] not in H.D.index:
        H.local_unit(c["local"], c["target"], c["inflow"] + c.get("below", []))
    c["units"] = c["inflow"] + [c["local"]]
    return c


# ---------------------------------------------------------------- lake rule
def fit_rule(c):
    """Outflow rule of the lake, constrained least squares on the training days (as hybrid_aare_eval.fit_rules)."""
    q = {s: H.read_station(s, "Q").reindex(H.dates) for s in c["inflow"] + [c["target"]] + c.get("below", [])}
    ok = H.training_days()
    qtar = q[c["target"]] - sum((q[b] for b in c.get("below", [])), 0.0)
    qin = sum(q[s] for s in c["inflow"]); qin = qin * (qtar[ok].mean() / qin[ok].mean())   # observed inflow scaled to the mean outflow
    h = H.read_station(c["level"], "W").reindex(H.dates); qo = q[c["target"]] - sum((q[b] for b in c.get("below", [])), 0.0); q7 = qin.rolling(7, min_periods=7).mean()
    m = ok & h.notna().to_numpy() & qo.notna().to_numpy() & qin.notna().to_numpy() & q7.notna().to_numpy()
    h0 = float(h[m].mean())
    lower = np.r_[np.full(5, -np.inf), 0.0, 0.0, 0.0, 0.0]
    coef = lsq_linear(E.rule_features(h[m].to_numpy() - h0, H.dates[m].dayofyear.to_numpy(), qin[m].to_numpy(), q7[m].to_numpy()), qo[m].to_numpy(),
                      bounds=(lower, np.full(E.NCOEF, np.inf))).x
    return dict(h0=h0, coef=coef, area=c["area"], level=h, proxy=qin)


# ---------------------------------------------------------------- hybrid
def run_hybrid(c, st, ref, tag, dP=1.0, dT=0.0):
    nets = []
    for f in sorted(H.OUT.glob(f"net{tag}_s[012].pt")):
        n = H.ParamNet(len(H.STATIC), H.PARAMS_HR if "_hr" in tag else H.PARAMS); n.load_state_dict(torch.load(f)); n.eval(); nets.append(n)
    assert len(nets) == 3, "train seeds 0, 1, 2 first"
    A = H.attributes(st, ref); frac, ice = map(torch.from_numpy, H.band_fractions(st))
    cap = torch.from_numpy(H.D.loc[st, "hpn_res"].to_numpy(np.float32)); dzb = H.band_offsets(st)
    P, TB, PET = H.forcing(st, dP, dT); sins, summer = H.season()
    with torch.no_grad():
        dyn = H.glacier_state(*H.glacier_dyn(st), 0) if "_gd" in tag else None   # dynamic glacier extent, started in 1999
        hp = (torch.from_numpy(H.D.loc[st, "hpn_qs"].to_numpy(np.float32)), torch.from_numpy((H.dates.dayofweek >= 5).astype(np.float32))) if "_hr" in tag else None
        out = [H.simulate(P, TB, PET, sins, summer, frac, ice, cap, dzb, n(A), dyn=dyn, hp=hp) for n in nets]
    q, swe, mb = (sum(o[k] for o in out).numpy() / len(out) for k in range(3))
    fr = lambda v: pd.DataFrame(v, index=H.dates, columns=st)  # noqa: E731
    return fr(E.m3s(q, st)), fr(swe), fr(mb)


def with_lake(c, q, rule):
    """Gauges upstream of the lake from the hybrid, lake outflow by water balance."""
    qo, lev = E.route_lake(rule, q[c["units"]].sum(axis=1))
    qo = qo + (q[c["below"]].sum(axis=1) if c.get("below") else 0.0)   # tributaries joining below the lake
    return pd.concat([q[c["inflow"]], q[c.get("below", [])], pd.DataFrame({c["target"]: qo})], axis=1), lev


# ---------------------------------------------------------------- checks
def glacier_check(c, mb):
    """Simulated glacier mass balance against the GLAMOS geodetic balances of the glaciers in each gauged catchment."""
    import geopandas as gpd
    gl = gpd.read_file(H.ROOT / "data/Level0/glamos/sgi2016/SGI_2016_glaciers.shp").to_crs(H.POLY.crs)
    key = next(k for k in gl.columns if k.lower().replace("_", "-") == "sgi-id"); pts = gl.geometry.representative_point()
    v = []
    for l in open(H.ROOT / "data/Level0/glamos/volumechange.csv", encoding="latin-1").read().splitlines():
        if l[:1] in "AB" and "," in l:
            k = l.split(",")
            try:
                v.append(dict(id=k[0], y0=int(k[3][:4]), y1=int(k[4][:4]), area=float(k[5]), b=float(k[11])))
            except (ValueError, IndexError):
                continue
    v = pd.DataFrame(v); v = v[(v.y0 >= 1998) & (v.y1 - v.y0 >= 5)]; v["span"] = v.y1 - v.y0
    v = v.sort_values("span").groupby("id").tail(1)
    hy = mb.groupby(mb.index.year + (mb.index.month >= 10)).sum() / 1000.0
    rows = []
    for s in c["glacier_gauges"]:
        ids = set(gl[key][pts.within(H.POLY.geometry.loc[s].buffer(0))]); d = v[v.id.isin(ids)]
        if d.empty or s not in hy:
            continue
        sim = np.array([hy[s].loc[r.y0 + 1:r.y1].mean() for r in d.itertuples()])
        rows.append(dict(station=s, glaciers=len(d), area_km2=d.area.sum(), years=f"{int(d.y0.median())}-{int(d.y1.median())}",
                         observed_m_we=float(np.average(d.b, weights=d.area)), simulated_m_we=float(np.average(sim, weights=d.area))))
    return pd.DataFrame(rows)


def swe_check(sim_swe, st):
    rows = []
    for s in st:
        try:
            ref = E.camels_swe(s)
        except KeyError:
            continue
        ref = ref[ref.index >= "2000-10-01"]; x = sim_swe[s].reindex(ref.index); apr = (ref.index.month == 4) & (ref.index.day == 1)
        rows.append(dict(station=s, apr1_ratio=x[apr].mean() / ref[apr].mean(), apr1_corr=np.corrcoef(x[apr], ref[apr])[0, 1], daily_corr=np.corrcoef(x, ref)[0, 1]))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- evaluation
def evaluate(b, var=""):
    torch.set_num_threads(4)
    c = setup(b); tag = "_" + b + var; T = list(c["gauges"])
    train_st = H.training_stations(c["target"]); print(b, "training stations:", len(train_st), "left out:", len(set(H.training_stations("2030")) ^ set(train_st)))
    units = sorted(set(T + c["units"] + c.get("below", []) + train_st))
    lake = c["lake"] is not None
    rule = fit_rule(c) if lake else None
    q, swe, mb = run_hybrid(c, units, train_st, tag)
    if lake:
        semi_q, lev = with_lake(c, q, rule)
        semi = pd.concat([q[[s for s in T if s not in semi_q]], semi_q], axis=1)[T]
    else:
        semi = q[T]
    model = E.train_lgb(train_st)
    g = E.run_lgb(model, sorted(set(T + train_st)))
    sims = {"hybrid (with lake)": semi, "hybrid (lumped)": q[T], "LightGBM": g[T]} if lake else {"hybrid": semi, "LightGBM": g[T]}
    t = E.score_table(sims, T); t.to_csv(H.OUT / f"{b}{var}_scores.csv", index=False, float_format="%.3f")
    print(f"\n=== {c['title']}, left out of training ===\n", t[t.period != "training years"].set_index(["station", "period", "model"]).sort_index().round(2).to_string())
    o = E.score_table({"hybrid": q[train_st], "LightGBM": g[train_st]}, train_st); o.to_csv(H.OUT / f"{b}{var}_scores_other.csv", index=False, float_format="%.3f")
    a = o.assign(low=o.low.abs(), peak=o.peak.abs(), vol=o.vol.abs()).groupby(["period", "model"])[["nse", "nse_log", "vol", "low", "peak"]].median()
    print("\n=== other stations: medians ===\n", a.round(3).to_string())

    if lake:
        # lake: level RMSE and outflow NSE, rule driven by observed inflow and by the hybrid
        bq = lambda f: sum((f(b) for b in c.get("below", [])), 0.0)  # noqa: E731
        obs, qo = rule["level"], H.read_station(c["target"], "Q").reindex(H.dates) - bq(lambda b: H.read_station(b, "Q").reindex(H.dates))
        tr = H.training_days(); clim = obs[tr].groupby(H.dates[tr].dayofyear).mean(); clim = pd.Series(clim.reindex(H.dates.dayofyear).interpolate().to_numpy(), H.dates)
        q_rule, h_rule = E.route_lake(rule, rule["proxy"]); rows = []
        for per, mask in E.PERIODS.items():
            d = pd.DataFrame({"o": obs, "rule": h_rule, "hyb": lev, "clim": clim, "qo": qo, "q_rule": q_rule, "q_hyb": semi_q[c["target"]] - (q[c["below"]].sum(axis=1) if c.get("below") else 0.0)}).dropna()
            d = d[mask(d.index) & (d.index >= "2000-01-01")]
            rm = lambda k: float(np.sqrt(((d[k] - d.o) ** 2).mean()))  # noqa: E731
            ns = lambda k: float(1 - ((d.qo - d[k]) ** 2).sum() / ((d.qo - d.qo.mean()) ** 2).sum())  # noqa: E731
            rows.append(dict(period=per, rmse_rule_observed_inflow=rm("rule"), rmse_hybrid_inflow=rm("hyb"), rmse_seasonal_mean=rm("clim"),
                             nse_outflow_observed_inflow=ns("q_rule"), nse_outflow_hybrid=ns("q_hyb")))
        lr = pd.DataFrame(rows); lr.to_csv(H.OUT / f"{b}{var}_lake.csv", index=False, float_format="%.3f"); print("\n=== lake (level RMSE in m; outflow NSE) ===\n", lr.round(3).to_string(index=False))

    gc = glacier_check(c, mb); gc.to_csv(H.OUT / f"{b}{var}_glacier.csv", index=False, float_format="%.3f"); print("\n=== glacier mass balance (GLAMOS), m w.e. per year ===\n", gc.round(2).to_string(index=False))
    sc = swe_check(swe, [s for s in T if s != c["target"]]); sc.to_csv(H.OUT / f"{b}{var}_swe.csv", index=False, float_format="%.3f"); print("\n=== snow (CAMELS-CH) ===\n", sc.round(2).to_string(index=False))

    qw = run_hybrid(c, units, train_st, tag, dP=1.1)[0]; qt = run_hybrid(c, units, train_st, tag, dT=2.0)[0]
    rs = E.response(semi, with_lake(c, qw, rule)[0].reindex(columns=T).combine_first(qw[T]), with_lake(c, qt, rule)[0].reindex(columns=T).combine_first(qt[T]), T, "hybrid") if lake else E.response(semi, qw[T], qt[T], T, "hybrid")
    rs += E.response(g, E.run_lgb(model, T, dP=1.1), E.run_lgb(model, T, dT=2.0), T, "LightGBM")
    r = pd.DataFrame(rs).sort_values(["station", "model"]); r.to_csv(H.OUT / f"{b}{var}_response.csv", index=False, float_format="%.3f")
    print("\n=== response to +10 % rain and +2 deg C ===\n", r.round(2).to_string(index=False))
    semi.join(g[T].add_suffix("_lgb")).to_csv(H.OUT / f"{b}{var}_discharge.csv", float_format="%.3f")
    if lake:
        figure(b + var, c, semi, g, lev, rule)


def figure(b, c, semi, g, lev, rule):
    ob = H.read_station(c["target"], "Q").reindex(H.dates); years = c["plot_year"]
    fig, ax = plt.subplots(len(years), 2, figsize=(13, 2.5 * len(years)), constrained_layout=True)
    for k, y in enumerate(years):
        m = H.dates.year == y
        ax[k, 0].plot(H.dates[m], ob[m], "k", lw=1.1, label="observed"); ax[k, 0].plot(H.dates[m], semi[c["target"]][m], lw=1, color="#1b6ca8", label="hybrid")
        ax[k, 0].plot(H.dates[m], g[c["target"]][m], lw=1, color="#d1700f", label="LightGBM"); ax[k, 0].set_ylabel(f"{y}\n{c['gauges'][c['target']]} (m$^3$/s)")
        ax[k, 1].plot(H.dates[m], rule["level"][m], "k", lw=1.1); ax[k, 1].plot(H.dates[m], lev[m], lw=1, color="#1b6ca8"); ax[k, 1].set_ylabel(f"Lake {c['lake']} level (m)")
    ax[0, 0].legend(frameon=False, ncol=3)
    fig.suptitle(f"{c['title']}, left out of training (2003, 2018, 2022: warm dry years, also excluded in time)")
    fig.savefig(H.ROOT / f"figures/hybrid_{b}.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    H.OUT.mkdir(exist_ok=True)
    if sys.argv[1] == "train":
        v = sys.argv[4] if len(sys.argv) > 4 else ""   # "_lq": log-discharge loss (low flows); "_gd": dynamic glacier extent; "_gdw": the same with a larger glacier-balance weight (0.25); "_hr": release rule with plant data (turbine cap, weekend); "_go": glacier target corrected by the geodetic balances of the training catchments
        c = setup(sys.argv[2]); H.train(int(sys.argv[3]), target=c["target"], tag="_" + sys.argv[2] + v, low_weight=1.0 if "lq" in v else 0.0, dyn="gd" in v, glacier_weight=0.25 if v.endswith("w") else None, hr="hr" in v, geodetic="go" in v)
    else:
        evaluate(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "")
