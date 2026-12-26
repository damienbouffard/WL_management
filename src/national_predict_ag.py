"""Model A retrained with the Vaud and Aargau-service stations (models/regional_v5_vhv_ag.txt, src/ag_retrain.py final) applied to every BAFU catchment:
same code as national_predict_v5.py, output data/Level2/national/q_sim_v7.npy (existing outputs untouched). Run from the project root: python src/national_predict_ag.py"""
import sys
from pathlib import Path
import numpy as np
import lightgbm as lgb
sys.path.insert(0, str(Path(__file__).resolve().parent))
import national_predict_v5 as NP

if __name__ == "__main__":
    from multiprocessing import Pool
    assert NP.feats == __import__("pandas").read_csv(NP.ROOT / "data/Level2/models/regional_v5_vhv_ag_features.csv", header=None)[0].tolist()
    NP.model = lgb.Booster(model_file=str(NP.ROOT / "data/Level2/models/regional_v5_vhv_ag.txt"))
    Q = np.full(NP.rain.shape, np.nan, np.float32)
    with Pool(2) as pool:
        for a, y in enumerate(pool.imap(NP.predict_one, range(len(NP.ids)), chunksize=8)):
            Q[:, a] = y
            if a % 500 == 0: print(a, "/", len(NP.ids), flush=True)
    np.save(NP.N / "q_sim_v7.npy", Q); print("done", Q.shape)
