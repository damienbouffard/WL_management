"""Schematics of the modelling framework and figures of the flood-alert trade-off.
  figures/framework_models.png       the model family (A to G): inputs, what each model does, where it is used
  figures/framework_forecast.png     the daily operational chain with the peak correction and the two alert levels
  figures/flood_alert_tradeoff.png   hit rate and false-alarm share against the alert threshold factor k (data/Level2/quality/flood_threshold_factor.csv)
Run from the project root: python src/framework_figures.py"""
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
C = dict(data="#dbe9f6", model="#dff0d8", prod="#fbe3df", opt="#fff4d6", ink="#1d2433", line="#5b6475")


def box(ax, x, y, w, h, title, body="", fc="#fff", fs=8.6, bold=True):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.012", fc=fc, ec=C["line"], lw=1))
    if body:
        ax.text(x + w / 2, y + h - 0.012, title, ha="center", va="top", fontsize=fs, weight="bold" if bold else None, color=C["ink"])
        ax.text(x + w / 2, y + h - 0.045, body, ha="center", va="top", fontsize=fs - 1.4, color=C["ink"], linespacing=1.3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, weight="bold" if bold else None, color=C["ink"], linespacing=1.3)


def arrow(ax, a, b, style="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=11, lw=1.2, color=C["line"], linestyle=ls, connectionstyle=f"arc3,rad={rad}"))


def canvas(w, h):
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(-0.04, 1); ax.axis("off"); return fig, ax


def framework_models():
    fig, ax = canvas(11, 7.0)
    ax.text(0.5, 0.975, "Modelling framework: one national model, local corrections, lakes, and physical cross-checks", ha="center", fontsize=12, weight="bold", color=C["ink"])
    # inputs
    ax.text(0.095, 0.915, "INPUTS", ha="center", fontsize=8.5, weight="bold", color=C["line"])
    for i, (t, b) in enumerate([("Weather", "MeteoSwiss rain and\ntemperature grids, 1999-;\nICON-CH2-EPS forecast\n(21 members, 5 days)"), ("Catchments", "9,129 catchments:\nbands, glaciers, karst,\nhydropower, lakes"), ("Observations", "BAFU discharge, level,\nwater temperature,\nalert thresholds")]):
        box(ax, 0.01, 0.70 - i * 0.235, 0.17, 0.19, t, b, C["data"])
    # models
    ax.text(0.505, 0.915, "MODELS", ha="center", fontsize=8.5, weight="bold", color=C["line"])
    M = [("A  Regional discharge", "gradient-boosted trees on weather,\nsnow, glacier and catchment descriptors;\nnatural flow of every reach\nNSE 0.70 at unseen stations", 0.215, 0.70, 0.23, 0.19),
         ("B  Local calibration", "seasonal bias correction from the\nstation record; AR(1) correction by\nthe last measurement\nNSE 0.82 / 0.86", 0.215, 0.465, 0.23, 0.19),
         ("C  Water temperature", "trees on air temperature, discharge,\nlake surface temperature (Simstrat)\nRMSE 1.1 deg C, 0.8 calibrated", 0.215, 0.23, 0.23, 0.19),
         ("D  Lake balance and routing", "level, inflow, outflow, rain,\nevaporation; fitted outflow rule\nplus decaying outflow correction\n11 lakes", 0.47, 0.70, 0.23, 0.19),
         ("E  Mitigation replay / optimizer", "changes the outflow of regulated\nlakes under the FOEN fact sheets;\nvolume above / below thresholds", 0.47, 0.465, 0.23, 0.19),
         ("G  Hybrid physics + learned parameters", "snow, glacier, soil, groundwater,\nreservoir; parameters from a network\ntested on six systems: Aare, Reuss,\nRhone, Limmat, Ticino, Alpine Rhine", 0.47, 0.23, 0.23, 0.19),
         ("H  Learned operation", "LightGBM on the natural flow of A for\n27 regulated stations; weekly cycle\nNSE 0.77 against 0.42 natural", 0.215, 0.015, 0.23, 0.17),
         ("Peak correction", "tail ratio r(p) of observed over\nmodel quantiles; annual maximum\nerror -19 % to -9 %", 0.47, 0.015, 0.23, 0.17)]
    for t, b, x, y, w, h in M:
        box(ax, x, y, w, h, t, b, C["opt"] if t.startswith(("G", "Peak")) else C["model"], fs=8.2)
    # products
    ax.text(0.885, 0.915, "PRODUCTS", ha="center", fontsize=8.5, weight="bold", color=C["line"])
    for i, (t, b) in enumerate([("Hydrology of Switzerland", "discharge and temperature of\nall reaches, lake balance"), ("Operational forecast", "5-day discharge, lake level,\nalerts (watch / warning)"), ("Storage and mitigation", "volume to store, replays of\nfour events, no-lakes case"), ("Scenarios", "+10 % rain, +2 K; lake rules\n(hybrid, as cross-check)")]):
        box(ax, 0.74, 0.725 - i * 0.2, 0.25, 0.165, t, b, C["prod"], fs=8.2)
    for y in (0.795, 0.56, 0.325):
        arrow(ax, (0.18, 0.79 if y == 0.795 else (0.555 if y == 0.56 else 0.32)), (0.213, y))
    arrow(ax, (0.33, 0.70), (0.33, 0.655)); arrow(ax, (0.447, 0.795), (0.468, 0.795)); arrow(ax, (0.585, 0.70), (0.585, 0.655)); arrow(ax, (0.447, 0.56), (0.468, 0.56))
    arrow(ax, (0.695, 0.80), (0.738, 0.81)); arrow(ax, (0.695, 0.74), (0.738, 0.66)); arrow(ax, (0.695, 0.56), (0.738, 0.44)); arrow(ax, (0.695, 0.32), (0.738, 0.26)); arrow(ax, (0.695, 0.1), (0.738, 0.58), ls="--")
    ax.text(0.01, -0.03, "Green: models in production. Yellow: models used as scenario tool or add-on, not as the production predictor.", fontsize=7.5, color=C["line"])
    fig.savefig(ROOT / "figures/framework_models.png", dpi=170); plt.close(fig)


def framework_forecast():
    fig, ax = canvas(11, 5.6)
    ax.text(0.5, 0.965, "Daily operational chain (python src/run_daily.py)", ha="center", fontsize=12, weight="bold", color=C["ink"])
    steps = [("1  Archive", "ICON-CH2-EPS run (00 UTC),\n21 members: station and\nnational catchment means", C["data"]), ("2  Update", "BAFU last 45 days;\npreliminary rain and\ntemperature grids", C["data"]),
             ("3  Model A", "natural discharge,\nevery member, with\nweather history", C["model"]), ("4  Calibrate", "station calibration and\nlast measurement\n(decay 0.8 per day)", C["model"]),
             ("5  Lakes", "routing of every member\nthrough 11 lakes; outflow\ncorrection decays", C["model"])]
    for i, (t, b, c) in enumerate(steps):
        box(ax, 0.015 + i * 0.198, 0.62, 0.17, 0.2, t, b, c, fs=8.8)
        if i:
            arrow(ax, (0.015 + i * 0.198 - 0.026, 0.72), (0.015 + i * 0.198, 0.72))
    ax.text(0.015, 0.575, "per station and day: control, 10 %, 50 %, 90 %, maximum of the 21 members", ha="left", fontsize=8.3, style="italic", color=C["line"])
    arrow(ax, (0.694, 0.62), (0.694, 0.52)); arrow(ax, (0.496, 0.62), (0.38, 0.5), ls="--")
    box(ax, 0.06, 0.3, 0.4, 0.2, "National forecast (all 9,129 catchments)", "model A only (natural flow, no calibration):\nratio to the station chain 0.99 (10-90 %: 0.92-1.08)\nfor the map and for ungauged reaches", C["model"], fs=8.8)
    box(ax, 0.52, 0.23, 0.46, 0.29, "Peak correction and alerts (src/flood_alerts.py)", "peak size:  q x r(p)   (station tail ratio)  ->  qp_*\nalerts (use the uncorrected value, thresholds are already\nscaled to the model's annual maxima):\n   warning  = control reaches the model threshold (k = 1.0)\n   watch    = any member reaches 0.8 x threshold", C["opt"], fs=8.8)
    box(ax, 0.06, 0.04, 0.9, 0.14, "Outputs: forecast_RUN.csv, lakes_RUN.csv, national_RUN.csv, daily_log.csv  ->  dashboard card 'Prevision a 5 jours'", "", C["prod"], fs=9)
    arrow(ax, (0.74, 0.23), (0.74, 0.18)); arrow(ax, (0.26, 0.3), (0.26, 0.18))
    ax.text(0.3, 0.52, "", fontsize=1)
    fig.savefig(ROOT / "figures/framework_forecast.png", dpi=170); plt.close(fig)


def tradeoff():
    t = pd.read_csv(ROOT / "data/Level2/quality/flood_threshold_factor.csv")
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.4), constrained_layout=True)
    for a, lev in zip(ax, (2, 3, 4)):
        for per, ls in (("test", "-"), ("dev", ":")):
            z = t[(t.per == per) & (t.lev == lev)]
            a.plot(z.k, z.POD, ls, color="#1b6ca8", marker="o", ms=3, label=f"hit rate ({'test 2024-26' if per == 'test' else 'development'})")
            a.plot(z.k, z.FAR, ls, color="#c0392b", marker="s", ms=3, label=f"false alarms / alerts ({'test' if per == 'test' else 'development'})")
        a.axvline(1.0, color="#999", lw=0.8); a.axvline(0.8, color="#999", lw=0.8, ls="--"); a.set_title(f"FOEN level {lev}", fontsize=10); a.set_xlabel("threshold factor k (1.0 = model threshold)"); a.set_ylim(0, 1); a.grid(alpha=0.25)
    ax[0].set_ylabel("share"); ax[0].legend(fontsize=6.5, frameon=False, loc="lower left")
    ax[2].text(0.82, 0.04, "watch", fontsize=7, color="#555"); ax[2].text(1.01, 0.04, "warning", fontsize=7, color="#555")
    fig.savefig(ROOT / "figures/flood_alert_tradeoff.png", dpi=150); plt.close(fig)


def synthesis():
    a = pd.read_csv(ROOT / "data/Level2/hybrid/synthesis_gd_hr_lq.csv").set_index("system"); b = pd.read_csv(ROOT / "data/Level2/hybrid/synthesis_gd_hr_lq_go.csv").set_index("system")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.3), constrained_layout=True); x = range(len(b))
    ax[0].bar([i - 0.2 for i in x], b.hybrid_nse, 0.4, color="#1b6ca8", label="hybrid"); ax[0].bar([i + 0.2 for i in x], b.lightgbm_nse, 0.4, color="#e08a1e", label="LightGBM")
    ax[0].set_xticks(list(x)); ax[0].set_xticklabels(b.index, fontsize=8); ax[0].set_ylabel("NSE, median of the gauges left out"); ax[0].legend(frameon=False, fontsize=8); ax[0].set_ylim(0, 1)
    g = b.index[b.glacier_bias_m_we_yr.notna()]; xx = range(len(g))
    ax[1].bar([i - 0.2 for i in xx], a.loc[g].glacier_bias_m_we_yr, 0.4, color="#999", label="before"); ax[1].bar([i + 0.2 for i in xx], b.loc[g].glacier_bias_m_we_yr, 0.4, color="#2e7d32", label="geodetic glacier term")
    ax[1].set_xticks(list(xx)); ax[1].set_xticklabels(g, fontsize=8); ax[1].axhline(0, color="k", lw=0.7); ax[1].set_ylabel("glacier balance, simulated - observed (m w.e./yr)"); ax[1].legend(frameon=False, fontsize=8)
    fig.savefig(ROOT / "figures/hybrid_synthesis.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    framework_models(); framework_forecast(); tradeoff(); synthesis()
