"""Figures made for the report (documents/2026-12-21_report_wl_management.pdf).

1. figures/report_chain.png            modeling chain (inputs, models A-E, outputs; dashed: tested or not yet built)
2. figures/report_events_flood.png     two flood events with the mitigation of the dashboard optimizer
3. figures/report_events_drought.png   two drought events
The event series come from data/Level2/report/mitigation_events.json, written by running the dashboard code itself
(src/dashboard/index.html in jsdom) for the four events, so that the figures show what the dashboard shows.
Run from the project root: python src/report_figures.py
"""
import json
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
INK, BLUE, RED, GREY, ORANGE, GREEN = "#1d2433", "#1b6ca8", "#c0392b", "#8a8f98", "#d1700f", "#2a7f3f"
LOW_LEVEL = {"L_Zürichsee": 405.45, "L_Bielersee": 428.60}   # BAFU fact sheets (lowest level with extra release), as in the dashboard
TITLES = {"luzern_flood_2021": "Lake Lucerne, flood of July 2021", "biel_flood_2005": "Jura lakes and Lake Biel, flood of August 2005",
          "biel_drought_2018": "Lake Biel and the Aare, low water of autumn 2018", "zurich_drought_2026": "Lake Zurich and the Limmat, low water of summer 2026"}


def chain():
    fig, ax = plt.subplots(figsize=(11.5, 6.6)); ax.set_xlim(0, 100); ax.set_ylim(-3, 60); ax.axis("off")

    def box(x, y, w, h, text, fc="#eef3f8", ec=BLUE, ls="-", fs=8, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=fc, ec=ec, lw=1.2, ls=ls))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, weight="bold" if bold else "normal", linespacing=1.25)

    def arrow(x0, y0, x1, y1, ls="-", c=INK):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=11, lw=1.2, color=c, ls=ls, shrinkA=0, shrinkB=0))

    ax.text(1, 58, "Modeling chain", fontsize=14, weight="bold", color=INK)
    ax.text(1, 55.6, "solid: in the dashboard    dashed: tested, not adopted, or not yet built", fontsize=8, color=GREY)
    # column headers
    for x, t in ((1, "DATA"), (27, "PREPARATION"), (50, "MODELS"), (81, "PRODUCTS")):
        ax.text(x, 52.2, t, fontsize=8, weight="bold", color=GREY)
    # data
    box(1, 43, 22, 7, "MeteoSwiss\nrain (RhiresD), air temperature\n(TabsD), 1 km, daily", fs=7.2)
    box(1, 33, 22, 7, "BAFU\ndischarge, level, temperature\n(173 rivers, 18 lakes)", fs=7.2)
    box(1, 23, 22, 7, "Catchment descriptors\nBAFU catchments, glaciers,\nhydropower, karst, land cover", fs=7.2)
    box(1, 13, 22, 7, "Simstrat (Eawag)\nlake surface temperature", fs=7.2)
    box(1, 3, 22, 7, "ICON forecasts (MeteoSwiss)\nnot yet archived", ls="--", ec=GREY, fc="#f6f6f6", fs=7.2)
    # preparation
    box(27, 38, 19, 12, "Elevation bands (9)\nsnow, ice melt, potential\nevaporation, rain sums,\ncalendar", fc="#f3f7ee", ec=GREEN, fs=7.2)
    box(27, 20, 19, 12, "Lake evaporation\n(bulk formula) and\nrain on the lake", fc="#f3f7ee", ec=GREEN, fs=7.2)
    box(27, 1.5, 19, 6.5, "Evaluation protocol\nspatial blocks, left-out years", fc="#f3f7ee", ec=GREEN, fs=7.2)
    # models
    box(50, 43, 27, 7, "A  Regional discharge (LightGBM)\nevery reach, natural flow", bold=True, fs=7.6)
    box(50, 33.5, 27, 7, "B  Local calibration (ridge)\ngauged stations, last measurement", fs=7.6)
    box(50, 24, 27, 7, "D  Lake water balance\nlevel, inflow, outflow", bold=True, fs=7.6)
    box(50, 5, 27, 7, "C  Water temperature (LightGBM)\nevery reach, local calibration", fs=7.6)
    box(50, 14.5, 27, 7, "E  Mitigation replay and optimizer\nlevers, travel times, rules", bold=True, fs=7.6)
    box(79, 45.5, 20, 5.2, "F  LSTM      G  Hybrid\n(alternatives to A)", ls="--", ec=ORANGE, fc="#fdf3e4", fs=7.2)
    # products
    box(81, 32, 18, 9, "Dashboard\nmap, station pages,\nevents", fc="#fbeeee", ec=RED, fs=7.4)
    box(81, 19, 18, 9, "Storage needed\nflood and drought,\nper lake and year", fc="#fbeeee", ec=RED, fs=7.4)
    box(81, 6, 18, 9, "Mitigation proposals\nreplay of past events\nwith new outflows", fc="#fbeeee", ec=RED, fs=7.4)
    # arrows
    arrow(23, 46.5, 27, 45); arrow(23, 26.5, 27, 42); arrow(23, 36.5, 50, 37); arrow(23, 26.5, 27, 26)
    arrow(23, 14, 50, 7.5); arrow(23, 16.5, 27, 22); arrow(23, 6.5, 27, 7, ls="--", c=GREY)
    arrow(46, 44.5, 50, 46.5); arrow(46, 26, 50, 27.5)
    arrow(63.5, 43, 63.5, 40.5); arrow(63.5, 33.5, 63.5, 31); arrow(63.5, 24, 63.5, 21.5)
    arrow(77, 46.5, 79, 47.5, ls="--", c=ORANGE)
    arrow(77, 36.5, 81, 37); arrow(77, 8.5, 81, 32.5); arrow(77, 27.5, 81, 24); arrow(77, 18, 81, 11)
    ax.text(1, -1.6, "Letters A to E: models in use; F, G: tested (workflow page 5). Forecast chain (ICON) is not yet built.", fontsize=7.5, color=GREY)
    fig.savefig(ROOT / "figures/report_chain.png", dpi=170, bbox_inches="tight"); plt.close(fig)


def dates(h, n, day):
    d0 = datetime.strptime(day, "%Y-%m-%d")
    return [d0 + timedelta(days=i - h) for i in range(n)]


def event_figure(keys, name):
    D = json.load(open(ROOT / "data/Level2/report/mitigation_events.json"))
    fig, axes = plt.subplots(len(keys), 3, figsize=(12.5, 3.3 * len(keys)), constrained_layout=True, squeeze=False)
    for r, key in enumerate(keys):
        e = D[key]; flood = e["event"]["kind"] == "flood"; t = dates(e["h"], e["n"], e["event"]["date"]); b, m = e["base"], e["mit"]
        main = e["site"]; levers = [l for l in e["lakes"] if l["lever"]]
        # (a) level of the lake of the event
        a = axes[r, 0]; L0, L1 = b["lakes"][main]["level0"], m["lakes"][main]["level"]
        a.plot(t, L0, color=INK, lw=1.4, label="observed"); a.plot(t, L1, color=BLUE, lw=1.6, label="with the manoeuvre")
        thr = e["lake_thr"].get(main) or []
        if flood and len(thr) > 1:
            a.axhline(thr[1], color=RED, ls="--", lw=1); a.text(t[0], thr[1], " alert threshold (degree 3)", color=RED, va="bottom", fontsize=7)
        if not flood and main in LOW_LEVEL:
            a.axhline(LOW_LEVEL[main], color=RED, ls="--", lw=1); a.text(t[0], LOW_LEVEL[main], " lowest level for extra release", color=RED, va="bottom", fontsize=7)
        a.set_ylabel("lake level (m a.s.l.)"); a.set_title(TITLES[key] + "\nlevel of " + next(l["name"] for l in e["lakes"] if l["id"] == main), fontsize=9, loc="left")
        # (b) outflows of the lever lakes
        a = axes[r, 1]; cols = [BLUE, ORANGE, GREEN]
        for c, l in zip(cols, levers):
            o0, o1 = b["lakes"][l["id"]]["out0"], m["lakes"][l["id"]]["out"]
            a.plot(t, o0, color=c, lw=1, ls=":"); a.plot(t, o1, color=c, lw=1.6, label=l["name"])
        a.set_ylabel("lake outflow (m$^3$/s)"); a.set_title("outflow: observed (dotted), with the manoeuvre (solid)", fontsize=9, loc="left"); a.legend(frameon=False, fontsize=7)
        # (c) the downstream station most changed
        a = axes[r, 2]; best, delta = None, -1
        for sid, s in m["stn"].items():
            q0, q1 = b["stn"][sid]["q0"], m["stn"][sid]["q"]
            d = max((abs(x - y) for x, y in zip(q0, q1) if x is not None and y is not None), default=0)
            if d > delta:
                best, delta = sid, d
        sinfo = next(s for s in e["stations"] if s["id"] == best)
        a.plot(t, b["stn"][best]["q0"], color=INK, lw=1.4); a.plot(t, m["stn"][best]["q"], color=BLUE, lw=1.6)
        if flood and len(sinfo["thr_flood"]) > 1:
            a.axhline(sinfo["thr_flood"][1], color=RED, ls="--", lw=1); a.text(t[0], sinfo["thr_flood"][1], " alert threshold (degree 3)", color=RED, va="bottom", fontsize=7)
        if not flood and sinfo["thr_low"] and sinfo["thr_low"][0]:
            a.axhline(sinfo["thr_low"][0], color=RED, ls="--", lw=1); a.text(t[0], sinfo["thr_low"][0], " Q347 (low-flow reference)", color=RED, va="bottom", fontsize=7)
        a.set_ylabel("discharge (m$^3$/s)"); a.set_title(sinfo["name"], fontsize=9, loc="left")
        for a in axes[r]:
            a.axvspan(t[m["r0"]], t[m["r1"]], color="#e9ecef", zorder=0); a.tick_params(labelsize=7); a.grid(alpha=0.2)
            for lab in a.get_xticklabels():
                lab.set_rotation(25)
        if r == 0:
            axes[r, 0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.savefig(ROOT / f"figures/{name}.png", dpi=150); plt.close(fig)


def river_calval():
    """Hydrographs and quantile-quantile plots at four stations, and distribution of scores over the 140 stations.
    Data: data/Level2/q_v5 (spatial cross-validation 1999-2023; regional = station not in training; calibrated = local ridge)."""
    import numpy as np
    import pandas as pd
    sc = pd.read_csv(ROOT / "data/Level2/q_v5/scores.csv"); cv = pd.read_csv(ROOT / "data/Level2/q_v5/cv_predictions.csv", parse_dates=["date"])
    med = sc.nse_reg_holdout.median()
    pick = {"glacier-fed": sc.loc[sc.glac.idxmax()], "median station": sc.loc[(sc.nse_reg_holdout - med).abs().idxmin()],
            "weaker station (10th percentile)": sc.loc[(sc.nse_reg_holdout - sc.nse_reg_holdout.quantile(0.1)).abs().idxmin()],
            "large river": sc.loc[sc.area_km2.idxmax()]}
    fig, axes = plt.subplots(4, 2, figsize=(12, 11.5), constrained_layout=True, gridspec_kw={"width_ratios": [2.3, 1]})
    for r, (kind, row) in enumerate(pick.items()):
        d = cv[cv.station == row.station].set_index("date").sort_index(); w = d["2020-01-01":"2022-12-31"]
        a = axes[r, 0]; a.plot(w.index, w.Q, color=INK, lw=1.1, label="observed"); a.plot(w.index, w.pred, color=ORANGE, lw=0.9, label="regional model (station unseen)")
        a.plot(w.index, w.cal, color=GREEN, lw=0.9, label="locally calibrated"); a.set_ylabel("discharge (m$^3$/s)")
        a.set_title(f"{row.label}  ({kind}; {row.area_km2:.0f} km$^2$): NSE {row.nse_reg_holdout:.2f} regional, {row.nse_cal_holdout:.2f} calibrated", fontsize=9, loc="left"); a.grid(alpha=0.2)
        if r == 0:
            a.legend(frameon=False, fontsize=7, ncol=3, loc="upper left")
        q = np.linspace(0.01, 0.999, 120); b = axes[r, 1]
        o = d.Q.quantile(q).values
        b.loglog(o, d.pred.quantile(q).values, color=ORANGE, lw=1.3); b.loglog(o, d.cal.quantile(q).values, color=GREEN, lw=1.3)
        lo, hi = o.min(), o.max(); b.plot([lo, hi], [lo, hi], color=GREY, ls="--", lw=0.8)
        b.set_xlabel("observed quantile (m$^3$/s)", fontsize=8); b.set_ylabel("model quantile", fontsize=8); b.set_title("quantile-quantile, daily, all years", fontsize=9, loc="left"); b.grid(alpha=0.2, which="both")
    fig.savefig(ROOT / "figures/report_river_calval.png", dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), constrained_layout=True)
    for a, (c1, c2, lab, xl) in zip(axes, (("nse_reg_holdout", "nse_cal_holdout", "NSE", (0, 1)), ("nse_log_reg_holdout", "nse_log_cal_holdout", "NSE of log discharge (low flows)", (0, 1)),
                                           ("vol_bias_reg_holdout", "vol_bias_cal_holdout", "mean-flow error (%)", (-60, 60)))):
        for c, col, nm in ((c1, ORANGE, "regional (unseen station)"), (c2, GREEN, "locally calibrated")):
            v = np.sort(sc[c].dropna().values); a.plot(v, np.arange(1, len(v) + 1) / len(v), color=col, lw=1.6, label=nm)
        a.set_xlim(*xl); a.set_xlabel(lab); a.set_ylabel("share of stations"); a.grid(alpha=0.2)
        if c1 == "nse_reg_holdout":
            a.axvline(0.5, color=GREY, ls=":", lw=0.8); a.legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(f"Distribution of scores over the {len(sc)} stations of domain C (spatial cross-validation)", fontsize=10)
    fig.savefig(ROOT / "figures/report_river_scores.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    chain()
    river_calval()
    event_figure(["luzern_flood_2021", "biel_flood_2005"], "report_events_flood")
    event_figure(["biel_drought_2018", "zurich_drought_2026"], "report_events_drought")
