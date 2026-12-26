"""Does adding the Aargau-service stations (src/ag_training_table.py) improve the regional discharge model A (same model/settings as src/vhv_retrain.py: feature set V8,
LightGBM on sqrt specific discharge, every 3rd day, 1999-2025)? Reference ("base") = the current v6 training set: BAFU domain-C stations + Vaud stations.
Test 1 (new stations): the 28 Aargau-service stations in 6 spatial blocks (KMeans on LV95 coordinates, seed 0; nested stations of one river share a block). For each block:
  base = BAFU + Vaud; aug = base + the AG stations of the other blocks (also weight 3, aug_w3). Scored on the held-out block (blind, no neighbours of the same river).
Test 2 (old stations): the 8 spatial blocks of regional_model_v5.py; base = BAFU outside the block + Vaud, aug = + AG. Scored on held-out BAFU stations (no harm elsewhere).
final: model with BAFU + Vaud + AG, saved as data/Level2/models/regional_v5_vhv_ag.txt (new name).
Outputs: data/Level2/q_v6/ag_retrain_test1_2026-12-26.csv, ag_retrain_test2_2026-12-26.csv. Run: python src/ag_retrain.py [1|2|final]"""
import sys, warnings
from pathlib import Path
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parent))
import q_v4_experiments as E  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
feats, params = E.EXP["V8"]
old = E.X[E.X.Q.notna()].copy(); old["w"] = 1.0


def load(f):
    d = pd.read_pickle(ROOT / f"data/Level2/q_v4/{f}"); d = d[d.Q.notna()].copy(); d["w"] = 1.0
    for c in [c for c in feats if c not in d.columns]: d[c] = np.nan
    return d


vhv, ag = load("table_vhv.pkl"), load("table_ag.pkl")
cols = list(dict.fromkeys(feats + ["station", "date", "Q", "y", "area_km2", "x", "ycoord", "w"]))
old, vhv, ag = old[cols], vhv[cols], ag[cols]
tr_ok = lambda d: (d.date <= "2025-12-31") & (d.date.dayofyear % E.STRIDE == 0) if False else (d.date <= "2025-12-31") & (d.date.dt.dayofyear % E.STRIDE == 0)


def fit(tr):
    return lgb.LGBMRegressor(**params).fit(tr[feats], tr["y"], sample_weight=tr["w"])


def pred(m, te):
    return np.clip(m.predict(te[feats]), 0, None) ** 2 * te["area_km2"].to_numpy() / 86.4


def score(d, col):
    out = []
    for s, g in d[d.date <= "2025-12-31"].groupby("station"):
        o, p = g.Q.to_numpy(), g[col].to_numpy()
        if len(o) < 365: continue
        e = 1e-2 * o.mean(); lo, lp = np.log(o + e), np.log(p + e); r = np.corrcoef(o, p)[0, 1]
        out.append(dict(station=s, nse=1 - ((o - p) ** 2).sum() / ((o - o.mean()) ** 2).sum(), nse_log=1 - ((lo - lp) ** 2).sum() / ((lo - lo.mean()) ** 2).sum(),
                        kge=1 - np.sqrt((r - 1) ** 2 + (p.std() / o.std() - 1) ** 2 + (p.mean() / o.mean() - 1) ** 2), bias_pct=100 * (p.mean() / o.mean() - 1)))
    return pd.DataFrame(out).set_index("station").add_suffix("_" + col)


test = sys.argv[1] if len(sys.argv) > 1 else "1"
base_tr = pd.concat([old[tr_ok(old)], vhv[tr_ok(vhv)]])
if test == "1":
    st = ag.drop_duplicates("station").set_index("station")[["x", "ycoord"]]
    blk = pd.Series(KMeans(6, n_init=10, random_state=0).fit_predict(st), index=st.index); print(blk.groupby(blk).apply(lambda s: list(s.index)).to_dict(), flush=True)
    base = fit(base_tr); res = []
    for b in sorted(blk.unique()):
        te = ag[ag.station.isin(blk.index[blk == b])].copy(); te["base"] = pred(base, te)
        tr_new = ag[~ag.station.isin(blk.index[blk == b])]; tr_new = tr_new[tr_ok(tr_new)]
        te["aug"] = pred(fit(pd.concat([base_tr, tr_new])), te); te["aug_w3"] = pred(fit(pd.concat([base_tr, tr_new.assign(w=3.0)])), te)
        res.append(te[["station", "date", "Q", "base", "aug", "aug_w3"]]); print("block", b, flush=True)
    R = pd.concat(res); S = pd.concat([score(R, c) for c in ("base", "aug", "aug_w3")], axis=1)
    S.round(3).to_csv(ROOT / "data/Level2/q_v6/ag_retrain_test1_2026-12-26.csv"); print(S.round(2).to_string()); print(S.median().round(3).to_string())
    print("stations improved (NSE) aug / aug_w3:", int((S.nse_aug > S.nse_base).sum()), int((S.nse_aug_w3 > S.nse_base).sum()), "of", len(S))
elif test == "final":
    m = fit(pd.concat([base_tr, ag[tr_ok(ag)]]))
    m.booster_.save_model(str(ROOT / "data/Level2/models/regional_v5_vhv_ag.txt")); pd.Series(feats).to_csv(ROOT / "data/Level2/models/regional_v5_vhv_ag_features.csv", index=False, header=False); print("saved regional_v5_vhv_ag.txt")
else:
    stt = old.drop_duplicates("station").set_index("station")[["x", "ycoord"]]
    km = KMeans(8, n_init=10, random_state=0).fit(stt); blk = pd.Series(km.labels_, index=stt.index)
    na = ag.drop_duplicates("station").set_index("station")[["x", "ycoord"]]; ablk = pd.Series(km.predict(na), index=na.index)
    nv = vhv.drop_duplicates("station").set_index("station")[["x", "ycoord"]]; vblk = pd.Series(km.predict(nv), index=nv.index)
    print("AG stations per block:", ablk.value_counts().to_dict(), flush=True)
    old["block"] = old.station.map(blk); ag["block"] = ag.station.map(ablk); vhv["block"] = vhv.station.map(vblk); res = []
    for b in sorted(old.block.unique()):
        te = old[old.block == b].copy(); tr = pd.concat([old[(old.block != b)][tr_ok(old[old.block != b])], vhv[vhv.block != b][tr_ok(vhv[vhv.block != b])]])
        te["base"] = pred(fit(tr), te); tra = ag[ag.block != b]; te["aug"] = pred(fit(pd.concat([tr, tra[tr_ok(tra)]])), te); res.append(te[["station", "date", "Q", "base", "aug"]]); print("block", b, flush=True)
    R = pd.concat(res); S = pd.concat([score(R, c) for c in ("base", "aug")], axis=1)
    S.round(3).to_csv(ROOT / "data/Level2/q_v6/ag_retrain_test2_2026-12-26.csv"); print(S.median().round(3).to_string()); print("stations improved (NSE):", int((S.nse_aug > S.nse_base).sum()), "of", len(S))
