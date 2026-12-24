"""The hybrid model (physics with learned parameters) for all 9,129 catchments: climate-sensitivity maps of mass-conserving discharge.

Networks: natall_gd_hr_lq_go (trained on all 140 stations, 3 seeds; variant: dynamic glacier extent, release rule with plant data, log loss, geodetic glacier term).
Inputs: the national weather arrays (data/Level2/national/rain.npy, tabs.npy, 1999 to 30 Nov 2026), descriptors of data/Level1/catchments (ezg_all_static.csv, glacier_features.csv,
hydropower_features.csv). Three runs: reference, +2 K, +10 % rain; catchments in chunks. The weather arrays have the dates of H.dates.
Outputs: data/Level2/national/hybrid_national_summary.csv (per catchment, 2000-2025: mean flow, low flow Q95, mean annual maximum, winter and summer flow, 1 April snow, glacier balance, for the three runs)
         and figures/hybrid_national_scenarios.png. The reference run is compared with the tree model v5 (q_sim_v5.npy) in the printout.
Run: python src/hybrid_national.py [--chunk N] [--limit N]   (--limit: first N catchments only, for a timing test)"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hybrid_aare as H  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = H.ROOT; NAT = ROOT / "data/Level2/national"; TAG = "_natall_gd_hr_lq_go"
CHUNK = int(sys.argv[sys.argv.index("--chunk") + 1]) if "--chunk" in sys.argv else 1500
LIMIT = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None


def national_descriptors(ids, rain):
    ez = pd.read_csv(ROOT / "data/Level1/catchments/ezg_all_static.csv").drop_duplicates("EZGNR").set_index("EZGNR")
    hp = pd.read_csv(ROOT / "data/Level1/catchments/hydropower_features.csv").set_index("EZGNR"); gl = pd.read_csv(ROOT / "data/Level1/catchments/glacier_features.csv").set_index("EZGNR")
    d = ez.reindex(ids)[["area_km2", "mean_z", "mean_s", "min_z", "max_z", "AS_Siedlungsflaechen", "AS_Landwirtschaftsflaechen", "AS_bestockteFlaechen", "AS_unproduktiveFlaechen", *H.BANDS, "y"]].copy()
    d["hpn_qs"] = pd.Series(ids, index=ids).map(hp.hp_storage_qturb_m3s).fillna(0) * 86.4 / d.area_km2; d["hpn_q"] = pd.Series(ids, index=ids).map(hp.hp_qturb_m3s).fillna(0) * 86.4 / d.area_km2
    d["hpn_res"] = pd.Series(ids, index=ids).map(hp.res_vol_Mm3).fillna(0) * 1e3 / d.area_km2
    d["gs"] = pd.Series(ids, index=ids).map(gl.glac_frac).fillna(0); d["gs_z"] = pd.Series(ids, index=ids).map(gl.glac_z_mean).fillna(d.mean_z)
    d["rain_mean_annual_mm"] = np.asarray(rain[:, :len(ids)]).mean(0) * 365.25   # same definition as the station table: mean annual catchment rain of the gridded product
    d["lat"] = 46.951 + (d.y - 1200000) / 111194.0
    return d


def run_chunk(idx, ids, nets, A, rain, tabs, dP, dT, Dn):
    sl = np.asarray(idx); st = [str(i) for i in ids[sl]]
    H.D = Dn.loc[st]   # the helpers read the descriptors from this table
    frac, ice = map(torch.from_numpy, H.band_fractions(st)); cap = torch.from_numpy(H.D["hpn_res"].to_numpy(np.float32)); dzb = H.band_offsets(st)
    p = torch.from_numpy(np.nan_to_num(rain[:, sl]) * dP); t = tabs[:, sl] + dT
    tb = t[:, :, None] + (H.LAPSE * (H.D["mean_z"].to_numpy(float)[:, None] - H.BAND_Z[None])).astype(np.float32)[None]
    re = H.re_fao(H.D["lat"].to_numpy(float), H.dates.dayofyear.to_numpy()); pet = np.where(t + 5 > 0, re / 2.45 * (t + 5) / 100.0, 0).astype(np.float32)
    sins, summer = H.season(); hp = (torch.from_numpy(H.D["hpn_qs"].to_numpy(np.float32)), torch.from_numpy((H.dates.dayofweek >= 5).astype(np.float32)))
    with torch.no_grad():
        dyn = H.glacier_state(*H.glacier_dyn(st), 0)
        out = [H.simulate(p, torch.from_numpy(tb.astype(np.float32)), torch.from_numpy(pet), sins, summer, frac, ice, cap, dzb, n(A[sl]), dyn=dyn, hp=hp) for n in nets]
    return [sum(o[k] for o in out).numpy() / len(out) for k in range(3)]   # q (mm/d), swe (mm), mass balance (mm/d), days x units


def summarize(q, swe, mb, area):
    y = (H.dates.year >= 2000) & (H.dates.year <= 2025); qm = q[y] * area[None] / 86.4   # m3/s
    yr = H.dates.year[y]; ann = pd.DataFrame(qm).groupby(yr.to_numpy()).max().mean().to_numpy(); mon = H.dates.month[y]
    apr1 = ((H.dates.month == 4) & (H.dates.day == 1) & y)
    gb = pd.DataFrame(mb[y]).groupby(yr.to_numpy()).sum().mean().to_numpy() / 1000.0
    return dict(mean_m3s=qm.mean(0), q95_m3s=np.quantile(qm, 0.05, axis=0), annual_max_m3s=ann, winter_m3s=qm[np.isin(mon, [12, 1, 2])].mean(0), summer_m3s=qm[np.isin(mon, [6, 7, 8])].mean(0), apr1_swe_mm=swe[apr1].mean(0), glacier_balance_m_we=gb)


def main():
    ids = pd.read_csv(NAT / "ids.csv").EZGNR.to_numpy(); ids = ids[:LIMIT] if LIMIT else ids
    rain = np.load(NAT / "rain.npy", mmap_mode="r"); tabs = np.load(NAT / "tabs.npy", mmap_mode="r"); Dn = national_descriptors(ids, rain); Dn.index = Dn.index.astype(str)
    assert rain.shape[0] == len(H.dates), (rain.shape, len(H.dates))
    ref = [s for s in sorted(H.X[H.X.Q.notna()].station.unique()) if s in H.D.index]; m, sd = H.D.loc[ref, H.STATIC].mean(), H.D.loc[ref, H.STATIC].std() + 1e-9
    A = torch.from_numpy(((Dn[H.STATIC] - m) / sd).fillna(0).clip(-4, 4).to_numpy(np.float32))
    nets = []
    for f in sorted(H.OUT.glob(f"net{TAG}_s[012].pt")):
        n = H.ParamNet(len(H.STATIC), H.PARAMS_HR); n.load_state_dict(torch.load(f)); n.eval(); nets.append(n)
    assert len(nets) == 3, "train natall seeds 0, 1, 2 first (hybrid_basins.py train natall SEED _gd_hr_lq_go)"
    area = Dn.area_km2.to_numpy(); res = {k: [] for k in ("ref", "warm2", "rain10")}; t0 = time.time()
    H_D = H.D
    for a in range(0, len(ids), CHUNK):
        idx = np.arange(a, min(a + CHUNK, len(ids))); H.D = H_D
        for k, (dP, dT) in {"ref": (1.0, 0.0), "warm2": (1.0, 2.0), "rain10": (1.1, 0.0)}.items():
            q, swe, mb = run_chunk(idx, ids, nets, A, np.asarray(rain[:, idx]), np.asarray(tabs[:, idx]) if True else None, dP, dT, Dn) if False else run_chunk(idx, ids, nets, A, rain, tabs, dP, dT, Dn)
            res[k].append(pd.DataFrame(summarize(q, swe, mb, area[idx]), index=ids[idx]))
        print(f"chunk {a // CHUNK + 1}/{(len(ids) + CHUNK - 1) // CHUNK} done, {(time.time() - t0) / 60:.1f} min", flush=True)
    H.D = H_D
    out = pd.concat({k: pd.concat(v) for k, v in res.items()}, axis=1); out.columns = [f"{a}_{b}" for a, b in out.columns]; out.insert(0, "area_km2", area)
    out.index.name = "EZGNR"; out.round(4).to_csv(NAT / ("hybrid_national_summary.csv" if not LIMIT else "hybrid_national_summary_test.csv"))
    sim = np.load(NAT / "q_sim_v5.npy", mmap_mode="r"); y = np.asarray((H.dates.year >= 2000) & (H.dates.year <= 2025)); qt = np.asarray(sim[:, :len(ids)])[y].mean(0)
    print("reference run against tree model v5, mean flow: median ratio %.2f, 10-90 %% %.2f-%.2f" % tuple(np.r_[np.median(out.ref_mean_m3s / qt), np.quantile(out.ref_mean_m3s / qt, [0.1, 0.9])]))
    print("+2 K: change of mean flow %.1f %%, winter %.1f %%, summer %.1f %%, Q95 %.1f %% (median over catchments)" % tuple(100 * np.median(out[f"warm2_{c}"] / out[f"ref_{c}"].replace(0, np.nan) - 1) for c in ("mean_m3s", "winter_m3s", "summer_m3s", "q95_m3s")))


if __name__ == "__main__":
    main()
