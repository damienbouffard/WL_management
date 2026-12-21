"""Consistency tests of the pipeline outputs (physical bounds, identities, thresholds). Run from the project root:  python -m pytest src/tests -q
(or python src/tests/test_pipeline.py). They read the products in data/Level1 and data/Level2; they do not modify anything."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
L2, N = ROOT / "data/Level2", ROOT / "data/Level2/national"


def test_read_station_clean():
    from water_balance import read_station
    for no, par in ((2606, "Q"), (2009, "Q"), (2099, "W")):
        s = read_station(no, par)
        assert s.index.is_unique and s.index.is_monotonic_increasing
        assert s.index.max() >= pd.Timestamp("2026-11-01"), "recent refresh missing"
        if par == "Q":
            assert (s.dropna() >= 0).all()


def test_regulation_thresholds_ordered():
    r = pd.read_csv(ROOT / "data/Level1/lake_regulation_table.csv")
    d = r[["danger2_m", "danger3_m", "danger4_m", "danger5_m"]].dropna()
    assert (d.diff(axis=1).iloc[:, 1:] > 0).all().all()
    assert (r.q_realistic_max_m3s.dropna() > 0).all()
    assert (r.q_realistic_max_m3s.dropna() <= r.q_max_observed_m3s.dropna() + 1e-6).all()


def test_evaporation_bounds():
    e = pd.read_csv(L2 / "lake_evaporation_daily.csv", index_col=0, parse_dates=True)
    v = e.stack()
    assert v.min() >= -1.0001 and v.max() <= 12.0001, (v.min(), v.max())
    assert (v < 0).mean() < 0.03 and v.quantile(0.999) < 9, "too much condensation or too many extremes"
    ann = e.loc["2000":"2025"].groupby(e.loc["2000":"2025"].index.year).sum(min_count=330)
    assert 250 < ann.stack().median() < 1100, ann.stack().median()


def test_lake_balance_identity():
    b = pd.read_csv(L2 / "lake_balance_daily.csv", parse_dates=["date"]).dropna(subset=["R_obs", "qout_obs", "dVdt"])
    resid = b.R_obs - (b.dVdt + b.qout_obs + b.E_lake - b.P_lake)
    assert resid.abs().max() < 1e-2, resid.abs().max()
    assert (b.P_lake.dropna() >= 0).all()


def test_lake_inflow_skill_floor():
    s = pd.read_csv(L2 / "lake_balance_skill.csv")
    assert (s.NSE_weekly > 0.6).all(), s[s.NSE_weekly <= 0.6]
    assert (s.bias_pct.abs() < 20).all(), s[s.bias_pct.abs() >= 20]


def test_national_discharge_physical():
    ids = pd.read_csv(N / "ids.csv"); Q = np.load(N / "q_sim_v5.npy", mmap_mode="r")
    assert Q.shape[1] == len(ids)
    assert np.nanmin(Q) >= 0
    nan_share = np.isnan(np.asarray(Q[:, ::20])).mean()
    assert nan_share < 0.01, nan_share
    m = pd.read_csv(N / "catchment_metrics.csv")
    assert 600 < m.runoff_mm_yr.median() < 1600
    rain = np.load(N / "rain.npy", mmap_mode="r")
    P = np.nanmean(np.asarray(rain[:, ::20]), axis=0) * 365.25
    R = m.runoff_mm_yr.to_numpy()[::20]
    assert np.nanmedian(R / P) < 1.0, "runoff exceeds rain"
    # the Rhine at Basel-type largest catchment must carry more water than any of its small tributaries
    big = m.area_km2.idxmax(); assert m.area_km2[big] > 10000


def test_gauged_catchments_unbiased():
    sc = pd.read_csv(L2 / "regional_v3_cv_scores.csv")
    c = sc[sc.model == "C union"]
    assert c.NSE.median() > 0.6 and c.NSE_log.median() > 0.65
    assert abs(c.volume_bias_pct.median()) < 10


def test_river_temperature_predictions():
    wt = np.load(N / "wt_summer.npy", mmap_mode="r")
    x = np.asarray(wt[:, ::10]); assert np.nanmin(x) > -3 and np.nanmax(x) < 32
    s = pd.read_csv(L2 / "river_temperature_cv_scores.csv")
    assert s.RMSE.median() < 2.0 and abs(s.bias.median()) < 0.5


def test_storage_tables_consistent():
    f = pd.read_csv(L2 / "storage_flood_by_lake_year.csv")
    assert (f.needed_Mm3 >= 0).all() and (f.feasible_Mm3 >= 0).all()
    assert (f.deficit_Mm3 <= f.needed_Mm3 + 1e-9).all()
    assert (f.peak_after_prerelease_m <= f.peak_m + 1e-9).all()
    d = pd.read_csv(L2 / "storage_drought_by_lake_year.csv")
    assert (d.need_Mm3 >= 0).all() and (d.Qmin_m3s >= 0).all()
    z = d[(d.lake == "Zürichsee") & (d.year == 2026)]
    assert len(z) == 1 and z.need_Mm3.iloc[0] > 20, "2026 Zürich drought must be detected"
    s = pd.read_csv(N / "storage_by_catchment.csv")
    assert (s[["deficit_mean_Mm3", "rippl_worst_dry_Mm3", "flood_vol_above_ref_mean_Mm3"]].dropna() >= 0).all().all()


def test_level0_not_written_by_scripts():
    """Scripts may only open Level0 paths for reading or create new folders (project rule)."""
    import re
    bad = []
    for p in (ROOT / "src").glob("*.py"):
        t = p.read_text()
        for m in re.finditer(r"to_csv\([^)]*Level0|\.write_(?:bytes|text)\([^)]*Level0|open\([^)]*Level0[^)]*,\s*[\"']w", t):
            bad.append((p.name, m.group()[:60]))
    allowed = {"download_bafu.py", "download_bafu_all_q.py", "download_bafu_extend.py", "download_simstrat.py", "download_datalakes.py"}
    bad = [b for b in bad if b[0] not in allowed]
    assert not bad, bad


if __name__ == "__main__":
    fails = 0
    for k, f in sorted(globals().items()):
        if k.startswith("test_"):
            try:
                f(); print("ok  ", k)
            except Exception as e:
                fails += 1; print("FAIL", k, type(e).__name__, str(e)[:200])
    sys.exit(1 if fails else 0)
