"""Tuning of the LSTM of src/lstm_benchmark.py without touching the test set.

SELECT : 4 spatial folds (KMeans seed 0); trained on 1999-2019 outside the fold, scored 2020-2023 at the held-out stations.
         This imitates the test (other stations AND later years).
TEST   : the 6 blocks and years of q_v4_experiments (trained 1999-2023, scored 2024-2026), run once for the chosen configuration.
Run from the project root:
  python src/lstm_v2.py select CONFIG FOLD SEED      one model (run several in parallel)
  python src/lstm_v2.py test CONFIG BLOCK SEED
  python src/lstm_v2.py score select|test CONFIG ... average of the seeds; also averaged with LightGBM
  python src/lstm_v2.py ensemble select|test       chosen ensemble, alone and blended with LightGBM
"""
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lstm_benchmark as B  # noqa: E402
from q_v4_experiments import EXP, STRIDE, X, report  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/Level2/lstm/v2"

# name: physical inputs, hidden size, dropout, weight decay, epochs, max learning rate
CONFIGS = {"base": (False, 64, 0.3, 0.0, 20, 6e-3), "phys": (True, 64, 0.3, 0.0, 20, 6e-3), "reg": (True, 64, 0.4, 0.05, 20, 6e-3),
           "short": (True, 64, 0.4, 0.05, 10, 6e-3), "big": (True, 128, 0.4, 0.05, 20, 4e-3),
           # second round
           "long": (True, 128, 0.4, 0.05, 36, 4e-3), "few": (True, 128, 0.4, 0.05, 24, 4e-3), "slow": (True, 128, 0.4, 0.05, 24, 1.5e-3),
           "root4": (True, 128, 0.4, 0.05, 24, 4e-3)}
FEW = ["area_km2", "mean_z", "mean_s", "max_z", "rain_mean_annual_mm", "AS_bestockteFlaechen", "AS_unproduktiveFlaechen", "gs", "hpn_qs", "hpn_res"]


ENSEMBLE, WEIGHT = ["big", "few", "root4"], 0.3   # chosen on SELECT: configurations and LSTM share of the blend


def ensemble(mode):
    preds = []
    for c in ENSEMBLE:
        files = sorted(OUT.glob(f"{mode}_{c}_b*_s0.csv"))
        preds.append(pd.concat([pd.read_csv(f, dtype={"station": str}, parse_dates=["date"]) for f in files]).set_index(["station", "date"]).pred)
    g = lightgbm_reference(mode).set_index(["station", "date"])
    m = g.join((sum(preds) / len(preds)).rename("lstm"), how="inner").reset_index().merge(X[["station", "date", "mean_z", "glac_frac"]], on=["station", "date"])
    for name, w in (("lightgbm", 0), ("lstm ensemble", 1), ("blend", WEIGHT)):
        r = report(m.assign(pred=(1 - w) * m.pred + w * m.lstm), name)
        print(f"{mode:6s} {name:14s}", {k: round(float(r[k]), 3) for k in ("n", "nse", "nse_log", "kge", "q95_bias_abs", "max_bias_abs", "nse_q25")})


def prepare(cfg):
    """Configuration-specific changes of the shared inputs and target."""
    if cfg == "few":
        keep = [(B.STATIC + B.HPN + B.GS).index(c) for c in FEW]
        B.stat = B.stat[:, keep]
    if cfg == "root4":
        B.Y = np.sqrt(B.Y)


def predict(cfg, net, st):
    p = B.predict(net, st)                      # squares the network output
    if cfg == "root4":
        p = (p * 86.4 / B.area) ** 2 * B.area / 86.4
    return p


def pivot(col):
    return X.pivot_table(index="date", columns="station", values=col).reindex(index=B.dates, columns=B.stations).fillna(0).to_numpy(np.float32)


def physical_inputs():
    """Snow and evaporation terms already used by the regional LightGBM model (regional_features_v4)."""
    return np.stack([np.sqrt(np.clip(pivot("bW0"), 0, None)) / 1.5, np.sqrt(np.clip(pivot("bswe"), 0, None)) / 8, pivot("pet") / 2.5,
                     np.sqrt(np.clip(pivot("ice7"), 0, None)) / 4, np.sqrt(np.clip(pivot("bmelt7"), 0, None)) / 4], 2).astype(np.float32)


def fit(cfg, train_st, train_end, seed):
    phys, hidden, drop, wd, epochs, lr = CONFIGS[cfg]
    if phys:
        B.dyn = np.concatenate([B.dyn[:, :, :2], physical_inputs()], 2)
    B.HIDDEN = hidden
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = B.Net(B.dyn.shape[2] + 2 + B.stat.shape[1]); net.drop.p = drop
    opt = torch.optim.AdamW(net.parameters(), lr=lr / 2, weight_decay=wd)
    sd = (np.nanstd(B.Y[:train_end], 0) + 0.1).astype(np.float32)
    per_epoch = int(len(train_st) * train_end / (B.SEQ - B.WARM) / B.BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * per_epoch)
    for ep in range(epochs):
        net.train(); tot = 0
        for _ in range(per_epoch):
            st = rng.choice(train_st, B.BATCH); end = rng.integers(B.SEQ, train_end + 1, B.BATCH)
            x, idx = B.batch_x(st, end)
            obs = torch.from_numpy(B.Y[idx, st[:, None]][:, B.WARM:]); ok = ~torch.isnan(obs)
            err = ((net(x)[:, B.WARM:] - torch.nan_to_num(obs)) / torch.from_numpy(sd[st][:, None])) ** 2
            loss = err[ok].mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
            tot += loss.item()
        print(f"{cfg} epoch {ep + 1}/{epochs} loss {tot / per_epoch:.3f}", flush=True)
    return net


def split(mode):
    k, seed = (4, 0) if mode == "select" else (6, 7)
    blk = KMeans(k, n_init=10, random_state=seed).fit_predict(B.meta[["x", "ycoord"]])
    train_end = "2019-12-31" if mode == "select" else "2023-12-31"
    score = ("2020-01-01", "2023-12-31") if mode == "select" else ("2024-01-01", "2026-12-31")
    return blk, int((B.dates <= train_end).sum()), score


def lightgbm_reference(mode):
    """The current regional model (V8) on exactly the same split."""
    f = OUT / f"lgb_{mode}.csv"
    if f.exists():
        return pd.read_csv(f, dtype={"station": str}, parse_dates=["date"])
    blk, train_end, (a, b) = split(mode)
    feats, params = EXP["V8"]
    d = X[X.Q.notna()].copy(); d["block"] = d.station.map(dict(zip(B.stations, blk))); d["pred"] = np.nan
    ok = (d.date <= B.dates[train_end - 1]) & (d.date.dt.dayofyear % STRIDE == 0)
    for k in sorted(set(blk)):
        import lightgbm as lgb
        m = lgb.LGBMRegressor(**params).fit(d.loc[ok & (d.block != k), feats], d.loc[ok & (d.block != k), "y"])
        te = (d.block == k) & (d.date >= a) & (d.date <= b)
        d.loc[te, "pred"] = np.clip(m.predict(d.loc[te, feats]), 0, None) ** 2 * d.loc[te, "area_km2"] / 86.4
    d = d[d.pred.notna()][["station", "date", "Q", "pred"]]; d.to_csv(f, index=False, float_format="%.4f")
    return d


def score(mode, cfg):
    parts = {}
    for f in sorted(OUT.glob(f"{mode}_{cfg}_b*_s*.csv")):
        parts.setdefault(f.stem.split("_s")[-1], []).append(pd.read_csv(f, dtype={"station": str}, parse_dates=["date"]))
    seeds = [pd.concat(v).set_index(["station", "date"]).pred for v in parts.values()]
    lstm = sum(seeds) / len(seeds)
    g = lightgbm_reference(mode).set_index(["station", "date"])
    m = g.join(lstm.rename("lstm"), how="inner").reset_index().merge(X[["station", "date", "mean_z", "glac_frac"]], on=["station", "date"])
    for name, p in ((f"lstm {cfg} ({len(seeds)} seed)", m.lstm), ("lightgbm", m.pred), ("average of both", (m.pred + m.lstm) / 2)):
        r = report(m.assign(pred=p), name)
        print(f"{mode:6s} {name:22s}", {k: round(float(r[k]), 3) for k in ("n", "nse", "nse_log", "kge", "q95_bias_abs", "max_bias_abs", "nse_q25")}, flush=True)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    mode = sys.argv[1]
    if mode == "ensemble":
        ensemble(sys.argv[2])
    elif mode == "score":
        for c in sys.argv[3:]:
            score(sys.argv[2], c)
    else:
        cfg, b, seed = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
        torch.set_num_threads(int(os.environ.get("LSTM_THREADS", "1")))
        blk, train_end, (a, z) = split(mode)
        ids = np.arange(len(B.stations))
        prepare(cfg)
        net = fit(cfg, ids[blk != b], train_end, 100 * seed + b)
        pred = predict(cfg, net, ids[blk == b])
        d = X[X.Q.notna() & X.station.isin([B.stations[i] for i in ids[blk == b]]) & (X.date >= a) & (X.date <= z)][["station", "date"]].copy()
        d["pred"] = pred[B.dates.get_indexer(d.date), d.station.map({s: i for i, s in enumerate(B.stations)}).to_numpy()]
        d.dropna().to_csv(OUT / f"{mode}_{cfg}_b{b}_s{seed}.csv", index=False, float_format="%.4f")
