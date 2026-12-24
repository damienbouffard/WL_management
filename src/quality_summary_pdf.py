"""Short PDF summary of the station-quality scores (median over stations), built from data/Level2/quality/summary_*.csv.
Output: documents/2026-12-24_station_quality_summary.pdf. Run from the project root: python src/quality_summary_pdf.py"""
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
Qd = ROOT / "data/Level2/quality"
OUT = ROOT / "documents/2026-12-24_station_quality_summary.pdf"
MN = {"regional": "Regional", "calibrated": "Calibrated", "climatology": "Climatology", "persistence": "Persistence"}


def tab(ax, df, y, title, fs=7):
    ax.text(0, y, title, fontsize=9, fontweight="bold", transform=ax.transAxes, va="top")
    t = ax.table(cellText=df.values, colLabels=list(df.columns), bbox=[0, y - 0.03 - 0.032 * (len(df) + 1), 1, 0.032 * (len(df) + 1)], cellLoc="center")
    t.auto_set_font_size(False); t.set_fontsize(fs)


def main():
    q = pd.read_csv(Qd / "summary_Q.csv"); w = pd.read_csv(Qd / "summary_WT.csv"); f = pd.read_csv(Qd / "summary_floods.csv")
    fig = plt.figure(figsize=(8.27, 11.69)); ax = fig.add_axes([0.08, 0.04, 0.84, 0.92]); ax.axis("off")
    fig2 = plt.figure(figsize=(8.27, 11.69)); ax2 = fig2.add_axes([0.08, 0.04, 0.84, 0.92]); ax2.axis("off")
    ax.text(0, 1, "Station-by-station model quality: summary", fontsize=13, fontweight="bold", va="top", transform=ax.transAxes)
    ax.text(0, 0.965, "Medians over stations. Development period 1999-2023; independent test period 2024-2026, identical for all models.\n"
            "Q: 140 river stations with a comparable (natural-flow) basin. Temperature: 69 stations. Spatial-block cross-validation for the regional model.", fontsize=7.5, va="top", transform=ax.transAxes)
    qt = q[q.period.isin(["development", "test"])].copy(); qt["model"] = qt.model.map(MN)
    qt = qt.sort_values(["model", "period"])[["model", "period", "KGE", "r", "alpha", "beta", "NSE", "NSE_log", "bias_pct", "skill_vs_clim"]].round(2)
    tab(ax, qt, 0.90, "Discharge")
    wt = w[w.period.isin(["development", "test"])].copy(); wt["model"] = wt.model.map(MN)
    wt = wt.sort_values(["model", "period"])[["model", "period", "RMSE", "MAE", "bias", "NSE", "skill_vs_clim"]].round(2)
    tab(ax, wt, 0.50, "Water temperature (°C)")
    ft = f[f.period.isin(["all", "test"])][["model", "period", "level", "n_events", "POD", "FAR", "peak_err_median"]].copy(); ft["model"] = ft.model.map(MN); ft = ft.round(2)
    tab(ax2, ft, 0.97, "Floods by FOEN danger level (2 = moderate, 3 = considerable, 4 = strong), 130 stations", fs=6.5)
    ax2.text(0, 0.45, "Reading: persistence (yesterday's measurement) is the hardest reference at a one-day lead time and beats both models in KGE; it is not\n"
            "available for a forecast beyond one day. The calibrated model improves on the regional model for 115 of 140 stations (discharge) and\n"
            "63 of 69 (temperature). Flood peaks are underestimated (median -19 to -28 %); few events fall in the 2024-2026 test period (16 at level 4).\n"
            "Scores by forecast lead time need weeks of archived ICON runs and are not yet available.", fontsize=7, va="top", transform=ax2.transAxes)
    # page 3: regulated stations, peak correction, flood-alert variants
    fig3 = plt.figure(figsize=(8.27, 11.69)); ax3 = fig3.add_axes([0.08, 0.04, 0.84, 0.92]); ax3.axis("off")
    rg = pd.read_csv(Qd / "regulated_scores.csv"); rg = rg[rg.period == "test"].groupby("model")[["NSE", "NSE_log", "KGE", "bias_pct"]].median().round(2).reset_index()
    rg["model"] = rg.model.map({"natural model": "Natural model (regional)", "seasonal calibration": "Seasonal calibration", "learned operation": "Learned operation", "persistence": "Persistence"})
    ax3.text(0, 1, "Regulated stations, peak correction and flood alerts", fontsize=13, fontweight="bold", va="top", transform=ax3.transAxes)
    tab(ax3, rg, 0.95, "27 regulated or diverted stations (outside the validated domain), median, test 2024-2026")
    ec = pd.read_csv(Qd / "extremes_correction_scores.csv"); ec["period"] = ec.period.str.replace("development (leave-one-year-out)", "development").str.replace(" 2024-2026", ""); ec = ec[["period", "model", "median_error_pct", "share_within_25pct", "n"]].round(2); tab(ax3, ec, 0.74, "Error of the annual maximum with the tail correction (median %, share of years within 25 %)")
    fc = pd.read_csv(Qd / "flood_classifier_scores.csv"); fc = fc[fc.period == "test"][["level", "method", "setting", "events", "hits", "alerts", "POD", "FAR", "F1"]].round(2); fc["method"] = fc.method.str.replace("threshold on model", "threshold"); tab(ax3, fc, 0.47, "Alert on a model threshold against a rain-and-model classifier, test 2024-2026", fs=6.5)
    ax3.text(0, 0.16, "Reading: for regulated stations the learned operation (natural flow, season, weekday) is the best predictor in NSE;\n"
             "persistence stays better in log NSE. The tail correction removes about half of the bias of the annual maximum but\n"
             "not the scatter; warnings are unchanged because the alert thresholds are already scaled to the model. A classifier using\n"
             "rain and model discharge together did not detect events better than a threshold on the model discharge.", fontsize=7, va="top", transform=ax3.transAxes)
    with PdfPages(OUT) as pdf:
        pdf.savefig(fig); pdf.savefig(fig2); pdf.savefig(fig3)
    print(OUT)


if __name__ == "__main__":
    main()
