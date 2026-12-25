"""Figures redrawn after the review of 25 December 2026 (comments of the project lead on the report).
  figures/framework_models_reviewed.png  the modeling framework with every model connected to its inputs and products
  figures/lake_balance_zoom.png          weekly inflow of the ten lakes, 2022-2026 (readable version of lake_balance_skill.png)
Run from the project root: python src/report_figures_review.py"""
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
C = dict(data="#dbe9f6", model="#dff0d8", prod="#fbe3df", opt="#fff4d6", ink="#1d2433", line="#5b6475")


def box(ax, x0, x1, y0, y1, title, body, fc, fs=9.5):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0.004,rounding_size=0.012", fc=fc, ec=C["line"], lw=1.1))
    ax.text((x0 + x1) / 2, y1 - 0.012, title, ha="center", va="top", fontsize=fs, weight="bold", color=C["ink"])
    ax.text((x0 + x1) / 2, y1 - 0.047, body, ha="center", va="top", fontsize=fs - 1.8, color=C["ink"], linespacing=1.3)


def arrow(ax, a, b, ls="-", label=None, lx=0.0, ly=0.0, head=True):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>" if head else "-", mutation_scale=13, lw=1.3, color=C["line"], linestyle=ls, shrinkA=0, shrinkB=0))
    if label:
        ax.text((a[0] + b[0]) / 2 + lx, (a[1] + b[1]) / 2 + ly, label, fontsize=7.4, color=C["line"], ha="center", va="center", style="italic",
                bbox=dict(fc="white", ec="none", pad=0.6))


def framework():
    fig = plt.figure(figsize=(11, 9.4)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.text(0.5, 0.985, "Modeling framework: every model, its inputs and its products", ha="center", va="top", fontsize=13, weight="bold", color=C["ink"])
    c1, c2, c3 = (0.02, 0.295), (0.37, 0.63), (0.705, 0.98)
    yi, y1, y2, y3, y4 = (0.865, 0.955), (0.655, 0.80), (0.44, 0.585), (0.225, 0.37), (0.02, 0.13)
    # inputs
    box(ax, 0.02, 0.15, *yi, "Weather", "rain, temperature\n(grids; ICON forecast)", C["data"], 9)
    box(ax, 0.165, 0.295, *yi, "Catchments", "bands, glaciers,\nkarst, hydropower", C["data"], 9)
    box(ax, *c2, *yi, "Observations", "BAFU discharge, level,\nwater temperature", C["data"], 9)
    box(ax, *c3, *yi, "Lake temperature", "Simstrat 1 m (Alplakes)", C["data"], 9)
    # models
    box(ax, *c1, *y1, "A  Regional discharge", "gradient-boosted trees;\nnatural flow of every reach,\nno station data\nNSE 0.70 at unseen stations", C["model"])
    box(ax, *c2, *y1, "B  Local calibration", "corrects A at a gauged station\nfrom its record and from the\nlast measurement\nNSE 0.81 / 0.86", C["model"])
    box(ax, *c3, *y1, "C  River temperature", "trees on air temperature, snow,\ndescriptors, lake temperature and\ndischarge where known (from B);\nlocal calibration at stations\nRMSE 1.5 / 0.8 deg C", C["model"])
    box(ax, *c1, *y2, "H  Learned operation", "trees on the natural flow of A\nat 27 regulated stations\n(weekly cycle)", C["model"])
    box(ax, *c2, *y2, "D  Lake balance and routing", "level, inflow, outflow, rain,\nevaporation; outflow rule\n11 lakes", C["model"])
    box(ax, *c3, *y2, "E  Mitigation replay", "changes the outflow of a lake\nwithin the BAFU rules and routes\nit downstream; optimizer", C["model"])
    box(ax, *c1, *y3, "G  Hybrid physics model", "snow, ice, soil, groundwater,\nreservoir; parameters learned\nby a network", C["opt"])
    box(ax, *c2, *y3, "Peak correction, alerts", "tail ratio of observed to model\nquantiles; watch and warning", C["opt"])
    # products
    box(ax, 0.02, 0.24, *y4, "Scenarios", "+2 K, +10 % rain,\nno lakes", C["prod"], 9)
    box(ax, 0.27, 0.49, *y4, "Operational forecast", "5-day discharge, lake\nlevel, alerts", C["prod"], 9)
    box(ax, 0.52, 0.74, *y4, "Hydrology of Switzerland", "maps and station pages\n(A, B, C, D)", C["prod"], 9)
    box(ax, 0.77, 0.98, *y4, "Storage and mitigation", "volume to store, replays\nof four events", C["prod"], 9)
    # input -> model
    arrow(ax, (0.09, yi[0]), (0.09, y1[1])); arrow(ax, (0.23, yi[0]), (0.23, y1[1]))
    arrow(ax, (0.50, yi[0]), (0.50, y1[1])); arrow(ax, (0.84, yi[0]), (0.84, y1[1]))
    # chain
    arrow(ax, (c1[1], 0.73), (c2[0], 0.73)); arrow(ax, (c2[1], 0.70), (c3[0], 0.70), ls="--")
    arrow(ax, (0.17, y1[0]), (0.17, y2[1])); arrow(ax, (0.50, y1[0]), (0.50, y2[1])); arrow(ax, (c2[1], 0.51), (c3[0], 0.51))
        # B -> peak correction, elbow through the gap between the columns
    ax.plot([0.40, 0.40, 0.333, 0.333], [0.655, 0.62, 0.62, 0.30], color=C["line"], lw=1.3); arrow(ax, (0.333, 0.30), (c2[0], 0.30))
    # products
    arrow(ax, (0.15, y3[0]), (0.15, y4[1])); arrow(ax, (0.42, y3[0]), (0.42, y4[1]))
    arrow(ax, (0.87, y2[0]), (0.87, y4[1]))
    ax.plot([0.667, 0.667], [0.73, 0.15], color="#aab0bd", lw=1.1, ls=":", zorder=0); arrow(ax, (0.667, 0.15), (0.667, y4[1]))
    for yy in (0.73, 0.51):
        ax.plot([c2[1], 0.667], [yy, yy], color="#aab0bd", lw=1.1, ls=":", zorder=0)
    # G cross-check with A
    ax.text(0.02, 0.185, "G is compared with A as a physical cross-check; it is not the production predictor.", fontsize=7.6, color=C["line"], style="italic")
    ax.text(0.02, 0.005, "Blue: inputs. Green: models in production. Yellow: add-on or scenario tool. Red: products. Dashed arrow: used only where the data exist.", fontsize=7.8, color=C["line"])
    fig.savefig(ROOT / "figures/framework_models_reviewed.png", dpi=170); plt.close(fig)


def lake_zoom():
    d = pd.read_csv(ROOT / "data/Level2/lake_balance_daily.csv", parse_dates=["date"]); sk = pd.read_csv(ROOT / "data/Level2/lake_balance_skill.csv").set_index("lake")
    lakes = list(sk.index)
    fig, axs = plt.subplots(5, 2, figsize=(11, 13), sharex=True)
    for ax, lake in zip(axs.flat, lakes):
        w = d[d.lake == lake].set_index("date")[["R_obs", "R_hat"]].resample("W").mean().loc["2022-01-01":]
        ax.plot(w.index, w.R_obs, lw=1.5, color="#1b6ca8", label="water balance (from level and outflow)"); ax.plot(w.index, w.R_hat, lw=1.5, color="#e08a1e", label="gauged tributaries + model A")
        ax.set_title(f"{lake}: NSE {sk.NSE_weekly[lake]:.2f} (1999-2026), mean difference {sk.bias_pct[lake]:+.0f} %", fontsize=10); ax.grid(alpha=0.25); ax.tick_params(labelsize=9)
        ax.set_ylabel("m$^3$/s", fontsize=9)
    axs.flat[0].legend(fontsize=8.5, loc="upper left", frameon=False)
    fig.suptitle("Weekly inflow to ten lakes, 2022-2026 (NSE is for the whole record 1999-2026)", fontsize=12, y=0.995); fig.tight_layout()
    fig.savefig(ROOT / "figures/lake_balance_zoom.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    framework(); lake_zoom()
