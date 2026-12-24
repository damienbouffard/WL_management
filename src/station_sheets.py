"""Station sheets: one page per river station (discharge) and one per station with a temperature record, as a multi-page PDF.

Each discharge page: station card (map, area, mean altitude, glacier share, hydropower share, upstream stations, observation record and gaps), scores table
(regional model, calibrated model, climatology and persistence references; development and test periods; KGE with r, alpha, beta, NSE, log NSE, bias, skill
against the climatology), weekly time series with the development and test periods marked, climatology panels (one per series: week of the year in X,
years in grey, median in black, one year highlighted), observed against modelled weekly values, quantile-quantile plot, errors by season and flow regime,
and the flood scores (events, hits, false alarms, peak error, timing) for the BAFU danger levels 2 to 4.
Temperature pages: the same without discharge-specific items (RMSE, MAE, bias, skill; heat-wave error).
Needs data/Level2/quality/*.csv from station_quality.py and the cross-validation predictions. Run from the project root:
  python src/station_sheets.py [--only 2135,2009] [--year 2022]
Outputs: documents/station_sheets_Q.pdf, documents/station_sheets_WT.pdf  (documents/ is the place for reports; existing files are not overwritten without --force)
"""
import json
import sys
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, NullFormatter  # noqa: E402


def plain_log(ax, which="both"):
    f = FuncFormatter(lambda v, _: f"{v:g}")
    for a in (("x", "y") if which == "both" else (which,)):
        ax_ = ax.xaxis if a == "x" else ax.yaxis; ax_.set_major_formatter(f); ax_.set_minor_formatter(NullFormatter())
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
Q_DIR = ROOT / "data/Level2/quality"
C_OBS, C_REG, C_CAL = "#1b1b1b", "#d6604d", "#2e7d32"
DEV_END = pd.Timestamp("2023-12-31")


def weekly(s):
    return s.resample("W-SUN", label="left", closed="left").mean()


def load(var):
    if var == "Q":
        d = pd.read_csv(ROOT / "data/Level2/q_v5/cv_predictions.csv", dtype={"station": str}, parse_dates=["date"]).rename(columns={"Q": "obs", "pred": "regional", "cal": "calibrated"})
    else:
        d = pd.read_csv(ROOT / "data/Level2/wt_v3/cv_predictions.csv", dtype={"station": str}, parse_dates=["date"]).rename(columns={"WT": "obs", "WT_cv": "regional", "WT_cal": "calibrated"})
    return d


def clim_panel(ax, w, title, year, color, ylab, logy=False):
    """Weekly series w (index dates): one thin grey line per year, median in black, `year` highlighted."""
    df = pd.DataFrame({"v": w.values, "y": w.index.year, "k": np.minimum((w.index.dayofyear - 1) // 7, 51) + 1}, index=w.index)
    piv = df.pivot_table(index="k", columns="y", values="v")
    for y in piv.columns:
        ax.plot(piv.index, piv[y], color="0.8", lw=0.6)
    ax.plot(piv.index, piv.median(axis=1), color="k", lw=1.4, label="median")
    if year in piv.columns:
        ax.plot(piv.index, piv[year], color=color, lw=1.4, label=str(year))
    ax.set_title(title, fontsize=7.5); ax.set_xlabel("week of the year", fontsize=6.5); ax.set_ylabel(ylab, fontsize=6.5); ax.tick_params(labelsize=6)
    if logy:
        ax.set_yscale("log"); plain_log(ax, "y")
    ax.legend(fontsize=5.5, frameon=False, loc="upper right")


def qq_panel(ax, o, m, c, ylab="model"):
    p = np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999])
    qo = np.quantile(o.dropna(), p)
    for s_, col, lab in ((m, C_REG, "regional"), (c, C_CAL, "calibrated")):
        z = s_.dropna()
        if len(z):
            ax.plot(qo, np.quantile(z, p), "o-", ms=2, lw=0.8, color=col, label=lab)
    lim = [max(qo.min(), 1e-3) / 1.3, qo.max() * 1.3]
    ax.plot(lim, lim, "k--", lw=0.6); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim); plain_log(ax)
    ax.set_xlabel("observed quantiles", fontsize=6.5); ax.set_ylabel(ylab + " quantiles", fontsize=6.5); ax.tick_params(labelsize=6); ax.set_title("quantile-quantile (daily, log)", fontsize=7.5); ax.legend(fontsize=5.5, frameon=False)


def fmt(v, k=2):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{k}f}"


def q_page(pdf, s, g, site, qj, geo, year):
    g = g.set_index("date").sort_index(); wo, wr, wc = (weekly(g[c]) for c in ("obs", "regional", "calibrated"))
    fig = plt.figure(figsize=(8.27, 11.69)); gs = fig.add_gridspec(6, 6, height_ratios=[0.95, 1.3, 1.1, 1.1, 1.1, 1.3], hspace=0.66, wspace=0.55, left=0.07, right=0.97, top=0.965, bottom=0.04)
    # card
    a = fig.add_subplot(gs[0, :4]); a.axis("off")
    n_obs = g.obs.notna().sum(); span = (g.index.max() - g.index.min()).days + 1
    lines = [site["name"], f"station {s}   river {site.get('river') or '–'}   basin {site['area']:.0f} km²   mean altitude {site['alt']:.0f} m",
             f"glacier share {100 * (site.get('glac') or 0):.0f} %   hydropower influence {'yes' if (site.get('hp') or 0) > 0.1 else 'no'}   upstream stations: {', '.join(site.get('up') or []) or 'none'}",
             f"lakes upstream: {len(site.get('sys_lakes') or [])}   record {g.index.min().date()} to {g.index.max().date()}   observed days {n_obs} ({100 * n_obs / span:.0f} % of the span)",
             f"model valid for comparison: {'yes' if site.get('model_valid') else 'no (regulated or diverted basin: the model gives natural flow)'}"]
    a.text(0, 1, lines[0], fontsize=12, fontweight="bold", va="top"); [a.text(0, 0.8 - 0.19 * i, t, fontsize=7.2, va="top") for i, t in enumerate(lines[1:])]
    m = fig.add_subplot(gs[0, 4:]); m.axis("off")
    for r in geo:
        if r["type"] == "border":
            for ring in r["rings"]:
                z = np.array(ring); m.plot(z[:, 0], z[:, 1], color="0.5", lw=0.6)
        elif r["type"] == "lake":
            for ring in r["rings"]:
                z = np.array(ring); m.fill(z[:, 0], z[:, 1], color="#cfe3ee", lw=0)
    m.plot(site["x"], site["y"], "o", color=C_REG, ms=5); m.set_aspect("equal")
    # scores
    t = fig.add_subplot(gs[1, :]); t.axis("off"); sc = qj.get("Q", {}); rows = []
    for mod in ("regional", "calibrated", "climatology", "persistence"):
        for per in ("development", "test"):
            z = sc.get(mod, {}).get(per)
            if z:
                rows.append([mod, per, fmt(z["KGE"]), fmt(z["r"]), fmt(z["alpha"]), fmt(z["beta"]), fmt(z["NSE"]), fmt(z["NSE_log"]), fmt(z["bias_pct"], 1), fmt(z["RMSE"], 2), fmt(z.get("skill_vs_clim"))])
    best = (qj.get("best") or {}).get("Q")
    t.set_title("Scores (development 1999-2023, test 2024-2026)" + (f"   best model on the test period: {best[0]} (KGE {best[2]:.2f})" if best else "") + "\npersistence = yesterday's measurement: a reference that the models, which use no measurement, cannot match at one day", fontsize=7.5, loc="left")
    if rows:
        tb = t.table(cellText=rows, colLabels=["model", "period", "KGE", "r", "alpha", "beta", "NSE", "NSE log", "bias %", "RMSE m³/s", "skill vs clim."], loc="upper center", cellLoc="center", colWidths=[0.13, 0.11] + [0.09] * 9)
        tb.auto_set_font_size(False); tb.set_fontsize(6.5); tb.scale(1, 1.15)
    # weekly series
    ts = fig.add_subplot(gs[2, :]); ts.axvspan(pd.Timestamp("2024-01-01"), wo.index.max(), color="#fff2cc", lw=0, label="test"); ts.plot(wo, color=C_OBS, lw=0.7, label="observed"); ts.plot(wr, color=C_REG, lw=0.6, label="regional"); ts.plot(wc, color=C_CAL, lw=0.6, label="calibrated")
    ts.set_ylabel("discharge m³/s (weekly mean)", fontsize=6.5); ts.tick_params(labelsize=6); ts.legend(ncol=4, fontsize=6, frameon=False, loc="upper left"); ts.set_title("weekly means; shaded: test period", fontsize=7.5)
    # climatology panels
    for i, (w, ttl, col) in enumerate(((wo, "observed", C_OBS), (wr, "regional model", C_REG), (wc, "calibrated model", C_CAL))):
        clim_panel(fig.add_subplot(gs[3, 2 * i:2 * i + 2]), w, ttl, year, col if col != C_OBS else "#1f77b4", "m³/s", logy=True)
    # scatter, qq, regimes
    sx = fig.add_subplot(gs[4, :2]); d = pd.concat([wo, wr, wc], axis=1, keys=["o", "r", "c"]).dropna(subset=["o"])
    sx.loglog(d.o, d.r, ".", ms=2, color=C_REG, alpha=0.4, label="regional"); sx.loglog(d.o, d.c, ".", ms=2, color=C_CAL, alpha=0.4, label="calibrated"); plain_log(sx)
    lim = [max(d.o.min(), 1e-3), d.o.max() * 1.3]; sx.plot(lim, lim, "k--", lw=0.6); sx.set_xlabel("observed (weekly)", fontsize=6.5); sx.set_ylabel("model (weekly)", fontsize=6.5); sx.tick_params(labelsize=6); sx.set_title("observed against model (weekly, log)", fontsize=7.5); sx.legend(fontsize=5.5, frameon=False)
    qq_panel(fig.add_subplot(gs[4, 2:4]), g.obs, g.regional, g.calibrated)
    rx = fig.add_subplot(gs[4, 4:]); reg = (qj.get("reg") or {}).get("Q", {}); labs = ["season_DJF", "season_MAM", "season_JJA", "season_SON", "low_flow(<P10)", "high_flow(>P90)", "flood(>P99)"]
    xs = np.arange(len(labs)); wd = 0.38
    for j, (mod, col) in enumerate((("regional", C_REG), ("calibrated", C_CAL))):
        rx.bar(xs + (j - 0.5) * wd, [(reg.get(mod, {}).get(l) or [0, np.nan])[1] if reg.get(mod, {}).get(l) else np.nan for l in labs], wd, color=col, label=mod)
    rx.axhline(0, color="k", lw=0.5); rx.set_xticks(xs); rx.set_xticklabels([l.replace("season_", "").replace("(", "\n(") for l in labs], fontsize=5, rotation=0); rx.tick_params(labelsize=5.5); rx.set_ylabel("bias %", fontsize=6.5); rx.set_title("bias by season and regime", fontsize=7.5); rx.legend(fontsize=5.5, frameon=False)
    # floods
    fx = fig.add_subplot(gs[5, :]); fx.axis("off"); fl = (qj.get("fl") or {}); rows = []
    for mod in ("regional", "calibrated"):
        for per in ("all", "test"):
            for lev in ("2", "3", "4"):
                z = ((fl.get(mod) or {}).get(per) or {}).get(lev)
                if z and (z[0] or z[2]):
                    rows.append([mod, per, lev, str(z[0]), str(z[1]), f"{z[1] / z[0]:.2f}" if z[0] else "–", str(z[2]), str(z[3]), f"{z[3] / z[2]:.2f}" if z[2] else "–", fmt(z[4], 0), fmt(z[5], 0), fmt(z[6], 1)])
    fx.set_title("Flood scores for BAFU danger levels (thresholds as daily-mean multiples of HQ2; see station_quality.py)", fontsize=8, loc="left")
    if rows:
        tb = fx.table(cellText=rows, colLabels=["model", "period", "level", "events", "hits", "POD", "model events", "false alarms", "FAR", "peak err %", "timing d", "obs level m³/s"], loc="upper center", cellLoc="center", colWidths=[0.1, 0.07, 0.06, 0.07, 0.06, 0.06, 0.1, 0.1, 0.06, 0.09, 0.08, 0.1])
        tb.auto_set_font_size(False); tb.set_fontsize(5.5); tb.scale(1, 0.8)
    else:
        fx.text(0, 0.6, "No BAFU danger thresholds or HQ2 for this station: flood scores not computed.", fontsize=7)
    pdf.savefig(fig); plt.close(fig)


def wt_page(pdf, s, g, site, qj, geo, year):
    g = g.set_index("date").sort_index(); wo, wr, wc = (weekly(g[c]) for c in ("obs", "regional", "calibrated"))
    fig = plt.figure(figsize=(8.27, 11.69)); gs = fig.add_gridspec(5, 6, height_ratios=[0.9, 1.3, 1.2, 1.2, 1.2], hspace=0.62, wspace=0.55, left=0.07, right=0.97, top=0.965, bottom=0.04)
    a = fig.add_subplot(gs[0, :4]); a.axis("off"); n_obs = g.obs.notna().sum()
    a.text(0, 1, site["name"] + "  (water temperature)", fontsize=12, fontweight="bold", va="top")
    a.text(0, 0.62, f"station {s}   basin {site['area']:.0f} km²   mean altitude {site['alt']:.0f} m   glacier share {100 * (site.get('glac') or 0):.0f} %\nrecord {g.index.min().date()} to {g.index.max().date()}, {n_obs} observed days", fontsize=7.2, va="top")
    m = fig.add_subplot(gs[0, 4:]); m.axis("off")
    for r in geo:
        if r["type"] == "border":
            for ring in r["rings"]:
                z = np.array(ring); m.plot(z[:, 0], z[:, 1], color="0.5", lw=0.6)
    m.plot(site["x"], site["y"], "o", color=C_REG, ms=5); m.set_aspect("equal")
    t = fig.add_subplot(gs[1, :]); t.axis("off"); sc = qj.get("WT", {}); rows = []
    for mod in ("regional", "calibrated", "climatology", "persistence"):
        for per in ("development", "test"):
            z = sc.get(mod, {}).get(per)
            if z:
                rows.append([mod, per, fmt(z["RMSE"]), fmt(z["MAE"]), fmt(z["bias"]), fmt(z["r"]), fmt(z["NSE"]), fmt(z.get("skill_vs_clim"))])
    best = (qj.get("best") or {}).get("WT"); t.set_title("Scores in °C" + (f"   best model on the test period: {best[0]} (RMSE {best[2]:.2f} °C)" if best else ""), fontsize=8, loc="left")
    if rows:
        tb = t.table(cellText=rows, colLabels=["model", "period", "RMSE", "MAE", "bias", "r", "NSE", "skill vs clim."], loc="upper center", cellLoc="center", colWidths=[0.15, 0.13] + [0.1] * 6); tb.auto_set_font_size(False); tb.set_fontsize(6.5); tb.scale(1, 1.2)
    ts = fig.add_subplot(gs[2, :]); ts.axvspan(pd.Timestamp("2024-01-01"), wo.index.max(), color="#fff2cc", lw=0); ts.plot(wo, color=C_OBS, lw=0.7, label="observed"); ts.plot(wr, color=C_REG, lw=0.6, label="regional"); ts.plot(wc, color=C_CAL, lw=0.6, label="calibrated")
    ts.set_ylabel("°C (weekly mean)", fontsize=6.5); ts.tick_params(labelsize=6); ts.legend(ncol=4, fontsize=6, frameon=False, loc="upper left"); ts.set_title("weekly means; shaded: test period", fontsize=7.5)
    for i, (w, ttl, col) in enumerate(((wo, "observed", C_OBS), (wr, "regional model", C_REG), (wc, "calibrated model", C_CAL))):
        clim_panel(fig.add_subplot(gs[3, 2 * i:2 * i + 2]), w, ttl, year, col if col != C_OBS else "#1f77b4", "°C")
    sx = fig.add_subplot(gs[4, :2]); d = pd.concat([wo, wr, wc], axis=1, keys=["o", "r", "c"]).dropna(subset=["o"])
    sx.plot(d.o, d.r, ".", ms=2, color=C_REG, alpha=0.4, label="regional"); sx.plot(d.o, d.c, ".", ms=2, color=C_CAL, alpha=0.4, label="calibrated"); lim = [d.o.min() - 1, d.o.max() + 1]; sx.plot(lim, lim, "k--", lw=0.6)
    sx.set_xlabel("observed (weekly)", fontsize=6.5); sx.set_ylabel("model (weekly)", fontsize=6.5); sx.tick_params(labelsize=6); sx.set_title("observed against model", fontsize=7.5); sx.legend(fontsize=5.5, frameon=False)
    mx = fig.add_subplot(gs[4, 2:4]); e = g.regional - g.obs; ec = g.calibrated - g.obs
    for ee, col, lab in ((e, C_REG, "regional"), (ec, C_CAL, "calibrated")):
        mx.plot(range(1, 13), [np.sqrt((ee[ee.index.month == k] ** 2).mean()) for k in range(1, 13)], "o-", ms=2.5, lw=0.9, color=col, label=lab)
    mx.set_xlabel("month", fontsize=6.5); mx.set_ylabel("RMSE °C", fontsize=6.5); mx.tick_params(labelsize=6); mx.set_title("error by month", fontsize=7.5); mx.legend(fontsize=5.5, frameon=False)
    rx = fig.add_subplot(gs[4, 4:]); reg = (qj.get("reg") or {}).get("WT", {}); labs = ["season_DJF", "season_MAM", "season_JJA", "season_SON", "heat(>P95, Jun-Sep)"]; xs = np.arange(len(labs)); wd = 0.38
    for j, (mod, col) in enumerate((("regional", C_REG), ("calibrated", C_CAL))):
        rx.bar(xs + (j - 0.5) * wd, [(reg.get(mod, {}).get(l) or [0, np.nan, np.nan])[2] if reg.get(mod, {}).get(l) else np.nan for l in labs], wd, color=col, label=mod)
    rx.set_xticks(xs); rx.set_xticklabels([l.replace("season_", "").replace("(", "\n(") for l in labs], fontsize=5); rx.tick_params(labelsize=5.5); rx.set_ylabel("RMSE °C", fontsize=6.5); rx.set_title("error by season and heat days", fontsize=7.5); rx.legend(fontsize=5.5, frameon=False)
    pdf.savefig(fig); plt.close(fig)


def main():
    only = None; year = 2022
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1].split(",")
    if "--year" in sys.argv:
        year = int(sys.argv[sys.argv.index("--year") + 1])
    qj = {r["id"]: r for r in json.load(open(ROOT / "data/Level2/dashboard_v2/quality.json"))["rows"]}
    sites = {r["id"]: r for r in json.load(open(ROOT / "data/Level2/dashboard_v2/sites.json"))["rows"]}
    geo = json.load(open(ROOT / "data/Level2/dashboard_v2/geo.json"))["rows"]
    for var, fn in (("Q", q_page), ("WT", wt_page)):
        out = ROOT / f"documents/station_sheets_{var}.pdf" if only is None else Path("/tmp/claude-1000/s/012830139627/scratchpad") / f"station_sheets_{var}_test.pdf"
        if only is None and out.exists() and "--force" not in sys.argv:
            print(out, "exists: use --force"); continue
        d = load(var); n = 0
        with PdfPages(out) as pdf:
            for s, g in sorted(d.groupby("station"), key=lambda kv: sites.get(kv[0], {}).get("name", kv[0])):
                if s not in sites or (only and s not in only) or g.obs.notna().sum() < 365:
                    continue
                site = sites[s]
                if var == "Q" and not site.get("model_valid"):
                    continue
                fn(pdf, s, g, site, qj.get(s, {}), geo, year); n += 1
        print(var, n, "pages ->", out)


if __name__ == "__main__":
    main()
