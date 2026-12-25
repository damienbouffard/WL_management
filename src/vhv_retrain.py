"""Does adding the Vaud stations (src/vhv_training_table.py) improve the regional discharge model A?  Same model and settings as regional_model_v5.py (feature set V8,
LightGBM on sqrt specific discharge, rows thinned to every 3rd day, trained on 1999-2025).

Test 1 (new stations, never seen): 14 Vaud stations in 7 random folds of 2. For each fold, base = model trained on the BAFU stations only (domain C, 140),
  aug = same plus the 12 other Vaud stations (also with weight 3, aug_w3). Scored on the held-out Vaud stations (1999-2025). This is the case of an ungauged outlet
  in a region where gauged neighbours were added.
Test 2 (old stations): the 8 spatial blocks of regional_model_v5.py (KMeans seed 0 on the BAFU stations; Vaud stations placed by nearest centre). For each block, base vs
  aug (Vaud stations outside the block added). Scored on the held-out BAFU stations: checks that the addition does no harm elsewhere.
Outputs: data/Level2/q_v6/vhv_retrain_test1_2026-12-25.csv, vhv_retrain_test2_2026-12-25.csv (per station scores). Run: python src/vhv_retrain.py [1|2]"""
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
new = pd.read_pickle(ROOT / "data/Level2/q_v4/table_vhv.pkl"); new = new[new.Q.notna()].copy(); new["w"] = 1.0
miss = [c for c in feats if c not in new.columns]; print("missing features in Vaud table:", miss, flush=True)
for c in miss: new[c] = np.nan
cols = list(dict.fromkeys(feats + ["station", "date", "Q", "y", "area_km2", "x", "ycoord", "w"]))
old, new = old[cols], new[cols]
tr_ok = lambda d: (d.date <= "2025-12-31") & (d.date.dt.dayofyear % E.STRIDE == 0)


def fit(tr):
    return lgb.LGBMRegressor(**params).fit(tr[feats], tr["y"], sample_weight=tr["w"])


def pred(m, te):
    return np.clip(m.predict(te[feats]), 0, None) ** 2 * te["area_km2"].to_numpy() / 86.4


def score(d, col):
    out = []
    for s, g in d[d.date <= "2025-12-31"].groupby("station"):
        o, p = g.Q.to_numpy(), g[col].to_numpy()
        if len(o) < 365: continue
        e = 1e-2 * o.mean(); lo, lp = np.log(o + e), np.log(p + e)
        r = np.corrcoef(o, p)[0, 1]
        out.append(dict(station=s, nse=1 - ((o - p) ** 2).sum() / ((o - o.mean()) ** 2).sum(), nse_log=1 - ((lo - lp) ** 2).sum() / ((lo - lo.mean()) ** 2).sum(),
                        kge=1 - np.sqrt((r - 1) ** 2 + (p.std() / o.std() - 1) ** 2 + (p.mean() / o.mean() - 1) ** 2), bias_pct=100 * (p.mean() / o.mean() - 1)))
    return pd.DataFrame(out).set_index("station").add_suffix("_" + col)


test = sys.argv[1] if len(sys.argv) > 1 else "1"
if test == "1":
    st = sorted(new.station.unique()); rng = np.random.default_rng(0); rng.shuffle(st); folds = [st[i::7] for i in range(7)]
    base = fit(old[tr_ok(old)]); res = []
    for k, f in enumerate(folds):
        te = new[new.station.isin(f)].copy(); te["base"] = pred(base, te)
        tr_new = new[~new.station.isin(f)]
        tr_new = tr_new[tr_ok(tr_new)]
        te["aug"] = pred(fit(pd.concat([old[tr_ok(old)], tr_new])), te)
        w3 = tr_new.assign(w=3.0); te["aug_w3"] = pred(fit(pd.concat([old[tr_ok(old)], w3])), te)
        res.append(te[["station", "date", "Q", "base", "aug", "aug_w3"]]); print("fold", k, f, flush=True)
    R = pd.concat(res); S = pd.concat([score(R, c) for c in ("base", "aug", "aug_w3")], axis=1)
    S.round(3).to_csv(ROOT / "data/Level2/q_v6/vhv_retrain_test1_2026-12-25.csv"); R.to_csv(ROOT / "data/Level2/q_v6/vhv_retrain_test1_predictions_2026-12-25.csv", index=False, float_format="%.4f")
    print(S.round(2).to_string()); print(S.median().round(3).to_string())
elif test == "final":
    # production-style model: BAFU domain-C stations + the Vaud stations, all 1999-2025; saved under NEW names (existing models are never overwritten)
    m = fit(pd.concat([old[tr_ok(old)], new[tr_ok(new)]]))
    m.booster_.save_model(str(ROOT / "data/Level2/models/regional_v5_vhv.txt")); pd.Series(feats).to_csv(ROOT / "data/Level2/models/regional_v5_vhv_features.csv", index=False, header=False); print("saved regional_v5_vhv.txt")
else:
    stt = old.drop_duplicates("station").set_index("station")[["x", "ycoord"]]
    km = KMeans(8, n_init=10, random_state=0).fit(stt); blk = pd.Series(km.labels_, index=stt.index)
    nb = new.drop_duplicates("station").set_index("station")[["x", "ycoord"]]; nblk = pd.Series(km.predict(nb), index=nb.index)
    print("Vaud stations per block:", nblk.value_counts().to_dict(), flush=True)
    old["block"] = old.station.map(blk); new["block"] = new.station.map(nblk); res = []
    for b in sorted(old.block.unique()):
        te = old[old.block == b].copy(); tr = old[(old.block != b) & tr_ok(old)]
        te["base"] = pred(fit(tr), te)
        trn = new[(new.block != b) & tr_ok(new)]
        te["aug"] = pred(fit(pd.concat([tr, trn])), te); res.append(te[["station", "date", "Q", "base", "aug"]]); print("block", b, flush=True)
    R = pd.concat(res); S = pd.concat([score(R, c) for c in ("base", "aug")], axis=1)
    S.round(3).to_csv(ROOT / "data/Level2/q_v6/vhv_retrain_test2_2026-12-25.csv")
    print(S.median().round(3).to_string()); print("stations improved (NSE):", int((S.nse_aug > S.nse_base).sum()), "of", len(S))
