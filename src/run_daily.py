"""Daily operational run: refresh the inputs, run the discharge and lake forecasts, and log the nowcast skill.

Steps (each one is skipped with a message if it fails, so the others still run):
  1. src/archive_icon.py                 (ICON-CH2-EPS archive of the latest run; --skip-archive to leave it out, e.g. when it runs on another machine)
  2. src/operational/update_bafu.py      (last 45 days of BAFU discharge and level)
  3. src/catchment_prelim.py             (preliminary daily MeteoSwiss grids)
  4. src/forecast_chain.py RUN           (discharge forecast of 140 stations, 21 members)
  5. src/forecast_lakes.py RUN           (level forecast of 11 lakes)
  6. src/national_forecast.py RUN        (natural discharge of all 9129 catchments, 21 members; needs src/national_prelim.py after step 3)
  7. src/national_postprocess.py RUN     (station-calibrated values at gauged catchments, map of the forecast against the 99th percentile)
Appends one line to data/Level2/forecast/daily_log.csv (run, steps that failed, median nowcast bias and NSE, lake levels at the end of the forecast).
RUN is the newest archived run (file name icon-ch2-eps_YYYYMMDDHH.npz) unless given as an argument.

Run from the project root, for example every day at 07:00 local time (cron):  python src/run_daily.py [YYYYMMDDHH] [--skip-archive]
"""
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/Level2/forecast"


def step(name, *args):
    r = subprocess.run([sys.executable, *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    print(f"[{name}] {'ok' if r.returncode == 0 else 'FAILED'}", flush=True)
    if r.returncode:
        print(r.stderr[-1500:], flush=True)
    return r.returncode == 0


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    failed = []
    steps = [("update_bafu", "src/operational/update_bafu.py", "--days", 45), ("catchment_prelim", "src/catchment_prelim.py"), ("national_prelim", "src/national_prelim.py")]
    if "--skip-archive" not in sys.argv:
        steps.insert(0, ("archive_icon", "src/archive_icon.py"))
    for name, *a in steps:
        if not step(name, *a):
            failed.append(name)
    runs = sorted(p.stem[-10:] for p in (ROOT / "data/Level0/icon_ch2_eps").glob("icon-ch2-eps_*.npz"))
    if not runs and not args:
        sys.exit("no archived ICON run")
    run = args[0] if args else runs[-1]
    for name, *a in (("forecast_chain", "src/forecast_chain.py", run), ("forecast_lakes", "src/forecast_lakes.py", run), ("national_forecast", "src/national_forecast.py", run), ("national_postprocess", "src/national_postprocess.py", run)):
        if not step(name, *a):
            failed.append(name)
    row = dict(run=run, finished_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"), failed=";".join(failed))
    try:
        nc = pd.read_csv(OUT / f"nowcast_check_{run}.csv", dtype={"station": str})
        row.update({f"nowcast_median_{c}": round(float(nc[c].median()), 3) for c in ("bias_raw_pct", "bias_cal_pct", "nse_cal", "nse_cal_last_obs")})
        lk = pd.read_csv(OUT / f"lakes_{run}.csv"); last = lk[(lk.scenario == "p50") & (lk.date == lk.date.max())]
        row.update({f"level_end_{r.lake.lower()}_m": r.level_m for r in last.itertuples()})
    except Exception as e:   # noqa: BLE001
        row["note"] = f"summary failed: {e}"
    log = OUT / "daily_log.csv"
    pd.concat([pd.read_csv(log, dtype=str) if log.exists() else pd.DataFrame(), pd.DataFrame([row]).astype(str)], ignore_index=True).to_csv(log, index=False)
    print(row)


if __name__ == "__main__":
    main()
