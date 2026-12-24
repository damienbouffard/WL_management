"""Hybrid (physics + learned parameters) rainfall-runoff model, tested on the Aare down to Thun.

Physics (mass conserving): 9 elevation bands with snow and glacier ice, soil store, two groundwater stores, hydropower reservoir;
lakes Brienz and Thun by water balance with an outflow rule fitted on the training years.
Learning: a small network maps catchment descriptors to the parameters (differentiable parameter learning).
Test design: every station hydrologically connected to the Aare at Thun is left out of training; the warm, dry years
WARM_DRY are left out of training for all stations. A LightGBM model (features V8) is trained on the same stations and years.

Run from the project root (needs PyTorch):
  python src/hybrid_aare.py train SEED     (run seeds 0 1 2)
  python src/hybrid_aare.py eval
"""
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calendar_features import calendar_frame  # noqa: E402
from q_v4_experiments import BANDS, EXP, STRIDE, X, scores  # noqa: E402
from regional_features import all_features, snow_model  # noqa: E402
from regional_features_v4 import BAND_Z, LAPSE, feature_frame, physics, re_fao  # noqa: E402
from water_balance import read_station  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/Level2/hybrid"
WARM_DRY = [2003, 2011, 2015, 2018, 2022]
TRAIN_END = 2023
SEQ, WARMUP, BATCH, ITER = 730, 365, 64, 900
GLACIER_WEIGHT, GLACIER_PROB, GLACIER_SD = 0.05, 0.35, 0.5   # glacier term of the loss: weight, share of iterations, tolerance (m w.e.)
GAUGES = {"2019": "Aare Brienzwiler", "2109": "Luetschine Gsteig", "2646": "Kander Emdthal", "2457": "Aare Ringgenberg", "2030": "Aare Thun"}
LAKES = {"Brienz": ("2023", 29.1e6, "2457"), "Thun": ("2093", 48.1e6, "2030")}   # level station, area m2, outflow station
STATIC = ["area_km2", "mean_z", "mean_s", "min_z", "max_z", "AS_Siedlungsflaechen", "AS_Landwirtschaftsflaechen", "AS_bestockteFlaechen",
          "AS_unproduktiveFlaechen", "rain_mean_annual_mm"] + BANDS + ["hpn_qs", "hpn_res", "gs"]

# ---------------------------------------------------------------- inputs
rain = pd.read_csv(ROOT / "data/Level2/catchment_rain_daily.csv", index_col=0, parse_dates=True)
temp = pd.read_csv(ROOT / "data/Level2/catchment_tabs_daily.csv", index_col=0, parse_dates=True)
dates = temp.index[temp.index.isin(rain.index)]
rain, temp = rain.loc[dates], temp.loc[dates]


def descriptors():
    s = pd.read_csv(ROOT / "data/Level1/station_static.csv", dtype={"station": str}).drop_duplicates("station").set_index("station")
    ez = pd.read_csv(ROOT / "data/Level1/catchments/ezg_all_static.csv").set_index("EZGNR")
    hp = pd.read_csv(ROOT / "data/Level1/catchments/hydropower_features.csv").set_index("EZGNR")
    gl = pd.read_csv(ROOT / "data/Level1/catchments/glacier_features.csv").set_index("EZGNR")
    e = s.EZGNR.astype(int)
    for c in BANDS:
        s[c] = e.map(ez[c])
    s["hpn_q"] = e.map(hp.hp_qturb_m3s).fillna(0) * 86.4 / s.area_km2
    s["hpn_qs"] = e.map(hp.hp_storage_qturb_m3s).fillna(0) * 86.4 / s.area_km2
    s["hpn_res"] = e.map(hp.res_vol_Mm3).fillna(0) * 1e3 / s.area_km2
    s["gs"] = e.map(gl.glac_frac).fillna(0); s["gs_z"] = e.map(gl.glac_z_mean).fillna(s.mean_z)
    sc = gpd.read_file(ROOT / "data/Level1/catchments/station_catchments.gpkg").set_index("station")
    s["lat"] = (46.951 + (sc.geometry.centroid.y - 1200000) / 111194.0).reindex(s.index)
    return s, sc


D, POLY = descriptors()


HELD = {}   # name -> set of stations left out of training (spatial blocks of the national test, hybrid_basins.py)


def connected(target="2030"):
    """Stations whose catchment lies inside, or contains, the catchment of the target gauge (default: the Aare at Thun)."""
    if target in HELD:
        return set(HELD[target])
    thun = POLY.geometry.loc[target].buffer(0)
    out = []
    for st, g in POLY.geometry.items():
        g = g.buffer(0)
        if g.intersection(thun).area > 0.5 * min(g.area, thun.area):
            out.append(st)
    return set(out)


def local_unit(name, big, parts):
    """Incremental catchment between a gauge and the gauges upstream of it (area-weighted difference)."""
    a = D.loc[big, "area_km2"] - D.loc[parts, "area_km2"].sum()
    row = D.loc[big].copy()
    for c in ["mean_z", "mean_s", "AS_Siedlungsflaechen", "AS_Landwirtschaftsflaechen", "AS_bestockteFlaechen", "AS_unproduktiveFlaechen",
              "rain_mean_annual_mm", "gs", "hpn_q", "hpn_qs", "hpn_res", "lat", *BANDS]:
        row[c] = max((D.loc[big, c] * D.loc[big, "area_km2"] - (D.loc[parts, c] * D.loc[parts, "area_km2"]).sum()) / a, 0)
    row["area_km2"] = a
    for df in (rain, temp):
        v = (df[big] * D.loc[big, "area_km2"] - (df[parts] * D.loc[parts, "area_km2"]).sum(axis=1, min_count=len(parts))) / a
        df[name] = v.clip(lower=0) if df is rain else v
    D.loc[name] = row


local_unit("loc_brienz", "2457", ["2019", "2109"])
local_unit("loc_thun", "2030", ["2457", "2646", "2488"])
UNITS_BRIENZ, UNITS_THUN = ["2019", "2109", "loc_brienz"], ["2646", "2488", "loc_thun"]


def band_fractions(st):
    """Area share of the bands and, within it, the glacierised share of the catchment (distributed around the mean glacier altitude)."""
    f = D.loc[st, BANDS].to_numpy(float); f = f / f.sum(1, keepdims=True)
    w = f * np.exp(-0.5 * ((BAND_Z[None] - D.loc[st, "gs_z"].to_numpy(float)[:, None]) / 350.0) ** 2) * (BAND_Z[None] >= 1700)
    g = w / np.maximum(w.sum(1, keepdims=True), 1e-9) * D.loc[st, "gs"].to_numpy(float)[:, None]
    for _ in range(3):   # a band cannot hold more ice than its area; move the excess upward
        for b in range(8):
            ex = np.maximum(g[:, b] - f[:, b], 0); g[:, b] -= ex; g[:, b + 1] += ex
    g = np.minimum(g, f)
    return f.astype(np.float32), g.astype(np.float32)


def forcing(st, dP=1.0, dT=0.0):
    """Tensors days x units: precipitation (mm/d), band temperature (days x units x 9), potential evaporation (mm/d)."""
    p = np.nan_to_num(rain[st].to_numpy(np.float32)) * dP
    t = temp[st].interpolate(limit_direction="both").to_numpy(np.float32) + dT
    tb = t[:, :, None] + (LAPSE * (D.loc[st, "mean_z"].to_numpy(float)[:, None] - BAND_Z[None])).astype(np.float32)[None]
    re = re_fao(D.loc[st, "lat"].to_numpy(float), dates.dayofyear.to_numpy())
    pet = np.where(t + 5 > 0, re / 2.45 * (t + 5) / 100.0, 0).astype(np.float32)
    return torch.from_numpy(p), torch.from_numpy(tb.astype(np.float32)), torch.from_numpy(pet)


def season():
    d = dates.dayofyear.to_numpy()
    return (torch.from_numpy(np.sin(2 * np.pi * (d - 80) / 365.25).astype(np.float32)),
            torch.from_numpy(((dates.month >= 5) & (dates.month <= 9)).astype(np.float32)))


# ---------------------------------------------------------------- model
#            name     low    high   log-scale
PARAMS = [("pcorr", 0.85, 1.35, 0), ("t_snow", -0.5, 2.5, 0), ("t_melt", -1.5, 1.5, 0), ("ddf_snow", 1.0, 7.0, 0), ("ddf_amp", 0.0, 0.6, 0),
          ("ddf_ice", 3.0, 12.0, 0), ("fc", 40.0, 600.0, 1), ("beta", 0.5, 5.0, 1), ("lp", 0.3, 1.0, 0), ("k0", 0.05, 0.6, 1), ("uzl", 1.0, 80.0, 1),
          ("k1", 0.02, 0.4, 1), ("perc", 0.1, 6.0, 1), ("k2", 0.001, 0.1, 1), ("res_f", 0.0, 0.8, 0), ("res_k", 0.003, 0.05, 1), ("pgrad", 0.0, 0.06, 0)]   # pgrad: precipitation increase per 100 m, catchment mean preserved


def simulate(p, tb, pet, sins, summer, frac, ice, cap, dzb, th, dyn=None, hp=None):
    """p, pet: days x units; tb: days x units x 9; th: units x parameters (order of PARAMS).
    Returns discharge (mm/d), catchment snow water equivalent (mm) and glacier surface mass balance (mm/d), all days x units."""
    pc, ts, tm, ds, da, di, fc, beta, lp, k0, uzl, k1, perc, k2, rf, rk, pg = th[:, :17].unbind(1)
    if hp is not None:   # release rule with plant data: turbine capacity of the storage plants (mm/d) and a weekend reduction of the release
        qs, weekend, we = hp[0], hp[1], th[:, 17]
    n = frac.shape[0]
    swe = torch.zeros(n, 9); sm = 0.5 * fc; s1 = torch.zeros(n); s2 = torch.zeros(n) + 50.0; res = torch.zeros(n)
    gtot_ref = ice.sum(1)
    if dyn is not None:   # dynamic glacier extent: ice area follows the ice volume (V-A scaling, exponent 1/1.375), updated every 1 October
        vol, h0w = dyn[2].clone(), dyn[1]; ice_ref = ice; ice = torch.minimum(ice_ref * dyn[0].unsqueeze(1), frac)
    gtot = ice.sum(1); land = frac - ice
    gain = torch.clamp(1.0 + pg.unsqueeze(1) * dzb, min=0.2)
    gain = gain / (frac * gain).sum(1, keepdim=True)   # redistribution of precipitation with elevation: catchment mean unchanged
    q: list[torch.Tensor] = []; sw: list[torch.Tensor] = []; mb: list[torch.Tensor] = []
    for i in range(p.shape[0]):
        t = tb[i]
        if i > 0 and bool(summer[i - 1] > summer[i]):   # 1 October: snow that survived the summer becomes firn (glacier storage)
            swe = torch.zeros(n, 9)
            if dyn is not None:
                af = torch.clamp((vol / h0w) ** (1 / 1.375), 0.05, 1.6); ice = torch.minimum(ice_ref * af.unsqueeze(1), frac); gtot = ice.sum(1); land = frac - ice
        pr = (p[i] * pc).unsqueeze(1) * gain
        snow = pr * torch.clamp((ts.unsqueeze(1) + 1.0 - t) / 2.0, 0.0, 1.0)
        ddf = (ds * (1.0 + da * sins[i])).unsqueeze(1)
        warm = torch.relu(t - tm.unsqueeze(1))
        swe = swe + snow
        melt = torch.minimum(swe, ddf * warm)
        swe = swe - melt
        water = pr - snow + melt
        # glacier ice melts where the snow is gone; its water goes directly to the fast store
        icem = di.unsqueeze(1) * warm * torch.exp(-swe / 20.0)
        gl = (ice * (water + icem)).sum(1)
        w = (land * water).sum(1)
        r = w * torch.clamp(sm / fc, 0.0, 1.0) ** beta
        sm = sm + w - r
        spill = torch.relu(sm - fc)
        sm = sm - spill
        et = torch.minimum(sm, pet[i] * (1.0 - gtot) * torch.clamp(sm / (lp * fc), 0.0, 1.0))
        sm = sm - et
        s1 = s1 + r + spill + gl
        q0 = k0 * torch.relu(s1 - uzl)
        q1 = k1 * s1
        pe = torch.minimum(perc, torch.relu(s1 - q0 - q1))
        s1 = s1 - q0 - q1 - pe
        s2 = s2 + pe
        q2 = k2 * s2
        s2 = s2 - q2
        out = q0 + q1 + q2
        # hydropower reservoir: stores part of the summer runoff, releases it in winter
        store = torch.minimum(out * rf * summer[i], cap - res)
        rel = rk * res * (1.0 - summer[i])
        if hp is not None:
            rel = torch.minimum(rel * (1.0 - we * weekend[i]), qs)
        res = res + store - rel
        q.append(out - store + rel)
        sw.append((frac * swe).sum(1))
        mb.append((ice * (snow - melt - icem)).sum(1) / torch.clamp(gtot, min=1e-6))
        if dyn is not None:
            vol = vol + (ice * (snow - melt - icem)).sum(1) / torch.clamp(gtot_ref, min=1e-6)
    return torch.stack(q), torch.stack(sw), torch.stack(mb)


PARAMS_HR = PARAMS + [("res_we", 0.0, 1.0, 0)]   # weekend reduction of the release of the hydropower reservoir


class ParamNet(nn.Module):
    def __init__(self, n_in, params=PARAMS):
        super().__init__()
        PARAMS = params  # noqa: N806
        self.net = nn.Sequential(nn.Linear(n_in, 48), nn.Tanh(), nn.Dropout(0.2), nn.Linear(48, 48), nn.Tanh(), nn.Linear(48, len(PARAMS)))
        with torch.no_grad():
            self.net[-1].weight *= 0.1; self.net[-1].bias.zero_()
        self.register_buffer("lo", torch.tensor([p[1] for p in PARAMS]))
        self.register_buffer("hi", torch.tensor([p[2] for p in PARAMS]))
        self.register_buffer("lg", torch.tensor([p[3] for p in PARAMS], dtype=torch.bool))

    def forward(self, a):
        u = torch.sigmoid(self.net(a))
        lin = self.lo + u * (self.hi - self.lo)
        log = torch.exp(torch.log(self.lo.clamp(min=1e-6)) + u * (torch.log(self.hi) - torch.log(self.lo.clamp(min=1e-6))))
        return torch.where(self.lg, log, lin)


def training_stations(target="2030"):
    c = connected(target)
    return [s for s in sorted(X[X.Q.notna()].station.unique()) if s not in c]


def attributes(st, ref):
    m, sd = D.loc[ref, STATIC].mean(), D.loc[ref, STATIC].std() + 1e-9
    return torch.from_numpy(((D.loc[st, STATIC] - m) / sd).fillna(0).clip(-4, 4).to_numpy(np.float32))


def observed(st):
    """Observed discharge in mm/d, days x stations."""
    out = []
    for s in st:
        q = read_station(s, "Q").reindex(dates)
        out.append((q * 86.4 / D.loc[s, "area_km2"]).to_numpy(np.float32))
    return np.stack(out, 1)


def band_offsets(st):
    return torch.from_numpy(((BAND_Z[None] - D.loc[st, "mean_z"].to_numpy(float)[:, None]) / 100.0).astype(np.float32))


def glamos_annual():
    """National mean annual balance of the GLAMOS reference glaciers per hydrological year, m w.e. (needs at least 10 glaciers)."""
    rows = []
    for l in open(ROOT / "data/Level0/glamos/massbalance_fixdate.csv", encoding="latin-1").read().splitlines()[9:]:
        c = l.split(",")
        try:
            rows.append((int(c[4][:4]), float(c[7]) / 1000.0, (pd.to_datetime(c[4]) - pd.to_datetime(c[2])).days))
        except (ValueError, IndexError):
            continue
    d = pd.DataFrame(rows, columns=["year", "ba", "span"]); d = d[d.span.between(330, 380)]
    g = d.groupby("year").ba.agg(["mean", "size"]); return g[g["size"] >= 10]["mean"]


REF_YEAR = 2013   # the Swiss glacier inventory SGI2016 describes the glacier extent around 2013


def glacier_dyn(st, dts=None):
    """Mean ice thickness (mm w.e., the same for every glacierised catchment) and the cumulative national mean mass balance
    (mm w.e.) at each date relative to the end of REF_YEAR (negative after it: ice lost). Used to start the ice volume at any date."""
    dts = dates if dts is None else dts
    b = glamos_annual(); b = b.reindex(range(1990, 2027)).interpolate(limit_direction="both").ffill() if len(b) else b
    hy = (dts.year + (dts.month >= 10)).to_numpy()
    cum = np.array([b.loc[REF_YEAR + 1:y - 1].sum() if y > REF_YEAR else -b.loc[y:REF_YEAR].sum() for y in hy]) * 1000.0
    a0 = (D.loc[st, "gs"] * D.loc[st, "area_km2"]).to_numpy(float)
    h0w = np.where(a0 > 0.05, 60000.0, 1e9)   # Swiss glaciers hold about 59 km3 of ice on 890 km2 (about 66 m ice, 60 m w.e.); the V-A scaling of one giant glacier would overstate it
    return torch.from_numpy(h0w.astype(np.float32)), torch.from_numpy(cum.astype(np.float32))


def glacier_state(h0w, cum, start, idx=None):
    """(area factor, h0w, ice volume in mm w.e. over the reference glacier area) at day index `start`."""
    h = h0w if idx is None else h0w[idx]
    vr = torch.clamp(1.0 + cum[start] / h, 0.05, 1.6)
    return vr ** (1 / 1.375), h, vr * h


def training_days():
    return ((dates.year >= 2000) & (dates.year <= TRAIN_END) & ~dates.year.isin(WARM_DRY))


def geodetic_offsets(st):
    """Regional correction of the glacier target: observed geodetic balance of the glaciers inside each catchment (GLAMOS volume change, SGI2016 outlines,
    intervals of at least 5 years from 1998) minus the mean national reference balance over the same years; m w.e. per year, 0 where there is no observation.
    Used for training stations only: the catchments left out of training never contribute."""
    import geopandas as gpd
    gl = gpd.read_file(ROOT / "data/Level0/glamos/sgi2016/SGI_2016_glaciers.shp").to_crs(POLY.crs)
    key = next(k for k in gl.columns if k.lower().replace("_", "-") == "sgi-id"); pts = gl.geometry.representative_point(); v = []
    for l in open(ROOT / "data/Level0/glamos/volumechange.csv", encoding="latin-1").read().splitlines():
        if l[:1] in "AB" and "," in l:
            k = l.split(",")
            try:
                v.append(dict(id=k[0], y0=int(k[3][:4]), y1=int(k[4][:4]), area=float(k[5]), b=float(k[11])))
            except (ValueError, IndexError):
                continue
    v = pd.DataFrame(v); v = v[(v.y0 >= 1998) & (v.y1 - v.y0 >= 5)]; v["span"] = v.y1 - v.y0; v = v.sort_values("span").groupby("id").tail(1)
    ref = glamos_annual(); ref = ref.reindex(range(1990, 2027)).interpolate(limit_direction="both"); off = np.zeros(len(st), np.float32)
    for j, s_ in enumerate(st):
        ids = set(gl[key][pts.within(POLY.geometry.loc[s_].buffer(0))]); d = v[v.id.isin(ids)]
        if d.empty:
            continue
        obs = float(np.average(d.b, weights=d.area)); mref = float(np.average([ref.loc[r.y0 + 1:r.y1].mean() for r in d.itertuples()], weights=d.area)); off[j] = obs - mref
    return off


def train(seed, target="2030", tag="", low_weight=0.0, dyn=False, glacier_weight=None, hr=False, geodetic=False):
    """tag and target select another test basin (hybrid_basins.py); the defaults reproduce the Aare test."""
    torch.set_num_threads(1); torch.manual_seed(seed); rng = np.random.default_rng(seed)
    st = training_stations(target); ntr = len(st); ref = list(st)
    if geodetic:   # glacier-only stations: catchments connected to the target also take part in the glacier term (geodetic balances, no discharge)
        st = st + [s_ for s_ in sorted(connected(target)) if s_ in D.index and s_ in rain.columns and s_ not in st and s_ in set(X[X.Q.notna()].station)]
    A = attributes(st, ref); frac, ice = map(torch.from_numpy, band_fractions(st))
    cap = torch.from_numpy(D.loc[st, "hpn_res"].to_numpy(np.float32)); dzb = band_offsets(st)
    P, TB, PET = forcing(st); sins, summer = season()
    gst = np.where((D.loc[st, "gs"] * D.loc[st, "area_km2"]).to_numpy() >= 3.0)[0]   # catchments with at least 3 km2 of ice
    gw = GLACIER_WEIGHT if glacier_weight is None else glacier_weight
    h0w, cum = glacier_dyn(st) if dyn else (None, None)
    goff = torch.from_numpy(geodetic_offsets(st)) if geodetic else torch.zeros(len(st))
    gtarget = glamos_annual(); gyears = [y for y in gtarget.index if 2001 <= y <= TRAIN_END and y not in WARM_DRY]
    ends = {y: int(np.where(dates == pd.Timestamp(f"{y}-09-30"))[0][0]) + 1 for y in gyears}
    y = np.sqrt(observed(st)); y[~training_days()] = np.nan; y[:, ntr:] = np.nan   # no discharge of the glacier-only stations
    sd = np.nan_to_num(np.nanstd(y, 0), nan=1.0) + 0.1; Y = torch.from_numpy(y); SD = torch.from_numpy(sd.astype(np.float32))
    last = int((dates.year <= TRAIN_END).sum())
    net = ParamNet(len(STATIC), PARAMS_HR if hr else PARAMS)
    hp_all = (torch.from_numpy(D.loc[st, "hpn_qs"].to_numpy(np.float32)), torch.from_numpy((dates.dayofweek >= 5).astype(np.float32))) if hr else None
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1.5e-2, total_steps=ITER)
    tot = 0.0
    for it in range(ITER):
        glac = rng.random() < GLACIER_PROB
        if glac:   # window ending on 30 September of a training year, batch of glacierised catchments
            year = int(rng.choice(gyears)); end = ends[year]
            b = torch.from_numpy(rng.choice(gst, min(BATCH, len(gst)), replace=False))
        else:
            b = torch.from_numpy(rng.choice(ntr, BATCH, replace=False)); end = int(rng.integers(SEQ, last))
        s = slice(end - SEQ, end)
        obs = Y[s][WARMUP:, b]; ok = ~torch.isnan(obs)
        q, _, mb = simulate(P[s][:, b], TB[s][:, b], PET[s][:, b], sins[s], summer[s], frac[b], ice[b], cap[b], dzb[b], net(A[b]), dyn=glacier_state(h0w, cum, end - SEQ, b) if dyn else None, hp=(hp_all[0][b], hp_all[1][s]) if hr else None)
        err = ((torch.sqrt(q[WARMUP:] + 1e-4) - torch.nan_to_num(obs)) / SD[b]) ** 2
        loss = err[ok].mean() if ok.any() else torch.zeros(())
        if low_weight:   # log-discharge term: weights low flows, which the square-root loss under-weights
            lq = torch.log(q[WARMUP:] + 0.2) - torch.log(torch.nan_to_num(obs) ** 2 + 0.2)
            loss = loss + (low_weight * (lq[ok] ** 2).mean() if ok.any() else 0.0)
        if glac:
            loss = loss + gw * (((mb[-365:].sum(0) / 1000.0 - (float(gtarget[year]) + goff[b])) / GLACIER_SD) ** 2).mean()
        if not ok.any() and not glac:   # window entirely in excluded years
            continue
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        tot += loss.item()
        if (it + 1) % 100 == 0:
            print(f"seed {seed} iteration {it + 1}/{ITER} loss {tot / 100:.3f}", flush=True); tot = 0.0
    torch.save(net.state_dict(), OUT / f"net{tag}_s{seed}.pt")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if sys.argv[1] == "train":
        train(int(sys.argv[2]))
    else:
        sys.modules["hybrid_aare"] = sys.modules[__name__]   # the evaluation imports this module by name
        import hybrid_aare_eval
        hybrid_aare_eval.TAG = sys.argv[2] if len(sys.argv) > 2 else ""   # e.g. _gd_hr_lq
        hybrid_aare_eval.evaluate()
