"""LSTM benchmark for discharge in ungauged basins, same protocol and scores as q_v4_experiments (stations of domain C).

Inputs per day: catchment rain, air temperature, season; per catchment: the static descriptors of the regional model.
Target: sqrt of the runoff (mm/day), loss divided by the station's variability (similar to the NSE loss of Kratzert et al. 2019).
The network reads windows of 365 days and is scored on the last 185 days of each window (the first 180 days fill its memory).
DEV : blocks 0..7 (seed 0), 1999-2023. TEST: 6 blocks (seed 7), trained 1999-2023 outside the block, scored 2024-2026 inside.
Run from the project root:  python src/lstm_benchmark.py dev 0      (one DEV fold, scores after every few epochs)
                            python src/lstm_benchmark.py test EPOCHS
"""
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parent))
from q_v4_experiments import GS, HPN, STATIC, X, report  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/Level2/lstm"
SEQ, WARM, HIDDEN, BATCH = 365, 180, 64, 96
torch.set_num_threads(int(os.environ.get("LSTM_THREADS", "4")))

rain = pd.read_csv(ROOT / "data/Level2/catchment_rain_daily.csv", index_col=0, parse_dates=True)
tabs = pd.read_csv(ROOT / "data/Level2/catchment_tabs_daily.csv", index_col=0, parse_dates=True)
dates = tabs.index
stations = sorted(X.loc[X.Q.notna(), "station"].unique())
meta = X.drop_duplicates("station").set_index("station").loc[stations]
area = meta.area_km2.to_numpy(float)
P = rain.reindex(dates)[stations].to_numpy(np.float32)
T = tabs[stations].to_numpy(np.float32)
Qobs = X.pivot_table(index="date", columns="station", values="Q").reindex(index=dates, columns=stations).to_numpy(np.float32)
Y = np.sqrt(np.clip(Qobs, 0, None) * 86.4 / area).astype(np.float32)
stat = meta[STATIC + HPN + GS].to_numpy(np.float64)
stat = np.nan_to_num((stat - np.nanmean(stat, 0)) / (np.nanstd(stat, 0) + 1e-9)).astype(np.float32)
season = np.stack([np.sin(2 * np.pi * dates.dayofyear / 365.25), np.cos(2 * np.pi * dates.dayofyear / 365.25)], 1).astype(np.float32)
dyn = np.stack([np.sqrt(np.clip(np.nan_to_num(P), 0, None)) / 1.5, np.nan_to_num(T) / 8.0], 2).astype(np.float32)   # days x stations x 2
TRAIN_END = int((dates <= "2023-12-31").sum())


class Net(torch.nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.lstm = torch.nn.LSTM(n_in, HIDDEN, batch_first=True)
        self.drop = torch.nn.Dropout(0.3)
        self.head = torch.nn.Linear(HIDDEN, 1)
        with torch.no_grad():
            self.lstm.bias_hh_l0[HIDDEN:2 * HIDDEN].fill_(2.0)   # start with a long memory (forget gate open)

    def forward(self, x):
        return self.head(self.drop(self.lstm(x)[0])).squeeze(-1)


def batch_x(st, end):
    """Windows ending (exclusive) at day index end for stations st: batch x SEQ x features."""
    idx = end[:, None] - SEQ + np.arange(SEQ)[None, :]
    x = np.concatenate([dyn[idx, st[:, None]], season[idx], np.repeat(stat[st][:, None, :], SEQ, 1)], 2)
    return torch.from_numpy(x), idx


def predict(net, st_list):
    net.eval(); out = np.full((len(dates), len(stations)), np.nan, np.float32)
    ends = list(range(SEQ, len(dates), SEQ - WARM)) + [len(dates)]
    with torch.no_grad():
        for i in range(0, len(st_list), 8):
            sts = st_list[i:i + 8]
            st = np.repeat(sts, len(ends)); end = np.tile(ends, len(sts))
            x, idx = batch_x(st, end)
            y = net(x).numpy()
            for k in range(len(st)):
                out[idx[k, WARM:], st[k]] = y[k, WARM:]
    return np.clip(out, 0, None) ** 2 * area[None, :] / 86.4


def train(train_st, epochs, seed=0, watch=None):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = Net(2 + 2 + stat.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    sd = np.nanstd(Y[:TRAIN_END], 0) + 0.1
    per_epoch = int(len(train_st) * TRAIN_END / (SEQ - WARM) / BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=6e-3, total_steps=epochs * per_epoch)
    for ep in range(epochs):
        net.train(); tot = 0; t0 = time.time()
        for _ in range(per_epoch):
            st = rng.choice(train_st, BATCH); end = rng.integers(SEQ, TRAIN_END + 1, BATCH)
            x, idx = batch_x(st, end)
            obs = torch.from_numpy(Y[idx, st[:, None]][:, WARM:]); ok = ~torch.isnan(obs)
            pred = net(x)[:, WARM:]
            err = ((pred - torch.nan_to_num(obs)) / torch.from_numpy(sd[st][:, None].astype(np.float32))) ** 2
            loss = err[ok].mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
            tot += loss.item()
        print(f"epoch {ep + 1}/{epochs} loss {tot / per_epoch:.3f} {time.time() - t0:.0f}s", flush=True)
        if watch is not None and (ep + 1) % 4 == 0:
            print(scores_of(predict(net, watch), watch, "dev", "watch"), flush=True)
    return net


def frame(pred, st_list, mode):
    d = X[X.Q.notna() & X.station.isin([stations[i] for i in st_list])][["station", "date", "Q", "mean_z", "glac_frac"]].copy()
    d["pred"] = pred[dates.get_indexer(d.date), d.station.map({s: i for i, s in enumerate(stations)}).to_numpy()]
    d = d[d.pred.notna()]
    return d[d.date <= "2023-12-31"] if mode == "dev" else d[d.date >= "2024-01-01"]


def scores_of(pred, st_list, mode, name):
    r = report(frame(pred, st_list, mode), name)
    return {k: (round(float(v), 3) if not isinstance(v, str) else v) for k, v in r.items()}


def blocks(mode):
    k, seed = (8, 0) if mode == "dev" else (6, 7)
    return KMeans(k, n_init=10, random_state=seed).fit_predict(meta[["x", "ycoord"]])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    mode = sys.argv[1]; blk = blocks(mode); ids = np.arange(len(stations))
    if mode == "dev":
        b = int(sys.argv[2])
        net = train(ids[blk != b], 24, watch=ids[blk == b])
        pred = predict(net, ids[blk == b])
        frame(pred, ids[blk == b], "dev")[["station", "date", "Q", "pred"]].to_csv(OUT / f"pred_dev_fold{b}.csv", index=False, float_format="%.4f")
    else:
        epochs = int(sys.argv[2]); full = np.full((len(dates), len(stations)), np.nan, np.float32)
        for b in sorted(set(blk)):
            net = train(ids[blk != b], epochs, seed=int(b)); full[:, blk == b] = predict(net, ids[blk == b])[:, blk == b]
            print("block", b, "done", flush=True)
        d = frame(full, ids, "test")
        d[["station", "date", "Q", "pred"]].to_csv(OUT / "pred_test.csv", index=False, float_format="%.4f")
        print(scores_of(full, ids, "test", "lstm"), flush=True)
