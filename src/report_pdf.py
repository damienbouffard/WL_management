"""Builds documents/2026-12-25_report_wl_management.pdf (English, reportlab).

All numbers come from files of the project (data/Level2/..., documents/*.md, LOG.md); the four event sections read
data/Level2/report/mitigation_events.json and the validation table reads data/Level2/report/validation_by_system.csv.
Figures: src/report_figures.py and the older scripts of src/. Run from the project root: python src/report_pdf.py
"""
import pandas as pd
import csv
import json
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "documents/2026-12-25_report_wl_management.pdf"
INK, BLUE, RED, GREY = colors.HexColor("#1d2433"), colors.HexColor("#1b6ca8"), colors.HexColor("#c0392b"), colors.HexColor("#6b7280")
W = A4[0] - 4.4 * cm

ss = getSampleStyleSheet()
B = ParagraphStyle("B", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.6, leading=13.2, alignment=TA_JUSTIFY, textColor=INK, spaceAfter=5)
H1 = ParagraphStyle("H1", parent=B, fontName="Helvetica-Bold", fontSize=17, leading=21, spaceBefore=4, spaceAfter=9, alignment=0, textColor=BLUE, keepWithNext=1)
H2 = ParagraphStyle("H2", parent=B, fontName="Helvetica-Bold", fontSize=11.5, leading=14, spaceBefore=8, spaceAfter=4, alignment=0, keepWithNext=1)
H3 = ParagraphStyle("H3", parent=B, fontName="Helvetica-Bold", fontSize=9.8, leading=12.5, spaceBefore=4, spaceAfter=2, alignment=0, keepWithNext=1)
CAP = ParagraphStyle("CAP", parent=B, fontSize=8.2, leading=10.5, textColor=GREY, alignment=0, spaceAfter=8)
SM = ParagraphStyle("SM", parent=B, fontSize=8.3, leading=10.6, alignment=0, spaceAfter=3)
CELL = ParagraphStyle("CELL", parent=B, fontSize=8.2, leading=10.2, alignment=0, spaceAfter=0)
CELLB = ParagraphStyle("CELLB", parent=CELL, fontName="Helvetica-Bold")
BUL = ParagraphStyle("BUL", parent=B, leftIndent=12, bulletIndent=2, spaceAfter=2.5)
NOTE = ParagraphStyle("NOTE", parent=B, fontSize=9.2, backColor=colors.HexColor("#fff4e5"), borderColor=colors.HexColor("#d1700f"), borderWidth=0.8, borderPadding=7, leading=12.6, alignment=0, spaceBefore=6, spaceAfter=12)

story = []
ORDER = ["framework_models_reviewed", "framework_forecast", "report_chain", "national_hydrology_maps", "regional_v3_cv", "report_river_calval", "report_river_scores", "river_temperature_cv", "lake_balance_zoom",
         "lake_policy_model", "hybrid_aare_thun", "max_rain_by_month", "hybrid_national_scenarios", "hybrid_synthesis", "lake_learning_noq", "national_forecast_2026122400", "extremes_correction", "flood_alert_tradeoff", "lake_limits_compliance", "lake_inflows_review_01", "lake_inflow_deficit", "vhv_retrain", "lake_drought_volume", "calibration_temporal", "lowflow_correction", "report_events_flood", "report_events_drought", "no_lakes_discharge", "no_lakes_extremes", "no_lakes_temperature_map",
         "hybrid_no_lakes", "report_dash_map", "report_dash_calibration", "report_dash_temperature"]
_seen = []


def R(key):
    return f"Figure {ORDER.index(key) + 1}"


import re as _re
_SYM = _re.compile(r"\b(e_0|t_0|Q_in|Q_out|Q_nat|Q_i|Q_347|Q_A|Q_B|V_y|A_c|T_s|T_m|T_b|p_c|d_s|d_a|d_i|k_0|k_1|k_2|k_r|f_r|s_1|s_2|q_0|q_1|q_2|q_p|theta_min|theta_max)\b")


def sub(t):
    """Subscripts for the symbols of the equations in running text (a whitelist, so that file names are not touched)."""
    return _SYM.sub(lambda m: m.group(1).split("_")[0] + "<sub>" + m.group(1).split("_", 1)[1] + "</sub>", t)


def P(t, s=B):
    story.append(Paragraph(sub(t), s))


def bullets(items):
    for t in items:
        story.append(Paragraph(t, BUL, bulletText="-"))


def fig(name, caption, width=W, maxh=None):
    p = ROOT / "figures" / name
    key = name[:-4]; _seen.append(key); assert ORDER[len(_seen) - 1] == key, f"figure order: {key} at position {len(_seen)}"
    caption = f"Figure {ORDER.index(key) + 1}. " + caption
    w, h = PILImage.open(p).size
    ww = width; hh = ww * h / w
    if maxh and hh > maxh:
        hh = maxh; ww = hh * w / h
    story.append(KeepTogether([Image(str(p), width=ww, height=hh), Paragraph(caption, CAP)]))


import io as _io
import matplotlib as _mpl
_mpl.use("Agg")
import matplotlib.pyplot as _plt
_EQN = [0]
_KEEP = []


def eq(tex, where=None):
    """Display equation, numbered at the right (LaTeX subset of matplotlib mathtext), with an optional 'where' line."""
    _EQN[0] += 1
    fig = _plt.figure(figsize=(0.1, 0.1)); fig.text(0, 0, f"${tex}$", fontsize=13)
    buf = _io.BytesIO(); fig.savefig(buf, format="png", dpi=300, bbox_inches="tight", pad_inches=0.03, transparent=True); _plt.close(fig)
    buf.seek(0); w, h = PILImage.open(buf).size; buf.seek(0); _KEEP.append(buf)
    k = 72 / 300 * 0.82; ww, hh = w * k, h * k
    if ww > W - 2.4 * cm:
        hh *= (W - 2.4 * cm) / ww; ww = W - 2.4 * cm
    t = Table([[Image(buf, width=ww, height=hh), Paragraph(f"({_EQN[0]})", CELL)]], colWidths=[W - 1.3 * cm, 1.3 * cm])
    t.setStyle(TableStyle([("ALIGN", (0, 0), (0, 0), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("ALIGN", (1, 0), (1, 0), "RIGHT"),
                           ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
    story.append(t)
    if where:
        P(where, SM)


def desc(items):
    """Bulleted description: a list of (label, text)."""
    for lab, t in items:
        story.append(Paragraph(sub(f"<b>{lab}.</b> {t}"), BUL, bulletText="-"))


def table(rows, widths, head=True, fs=None):
    data = [[Paragraph(str(c), CELLB if (head and i == 0) else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if head else 0)
    st = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor("#d0d5dd")),
          ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]
    if head:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef5"))]
    t.setStyle(TableStyle(st)); story.append(t); story.append(Spacer(1, 7))


def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(GREY)
    c.drawString(2.2 * cm, 1.2 * cm, "WL_management report, 25 Dec 2026. AI generated; review 1 by the project lead on 25 Dec 2026 (revision log, page 1).")
    c.drawRightString(A4[0] - 2.2 * cm, 1.2 * cm, f"{d.page}"); c.restoreState()


EV = json.load(open(ROOT / "data/Level2/report/mitigation_events.json"))
VAL = list(csv.DictReader(open(ROOT / "data/Level2/report/validation_by_system.csv")))

# ------------------------------------------------------------------ cover
story.append(Spacer(1, 1.6 * cm))
P("Protecting Swiss lakes and rivers against flood and drought", ParagraphStyle("T", parent=H1, fontSize=25, leading=30, textColor=INK))
P("A national hydrology, a lake water balance and a mitigation tool: methods, validation, examples and use", ParagraphStyle("T2", parent=B, fontSize=13, leading=17, textColor=GREY, alignment=0))
story.append(Spacer(1, 0.6 * cm))
P("<b>Aim.</b> The main goal is to evaluate the feasibility of an ALPWATERS website that integrates snow, rivers and lakes. The first step is to provide, for every lake, the information on all its tributaries "
  "(name, catchment, measured or modeled discharge and temperature). The benefit of the approach is judged with three questions, given in section 1.", ParagraphStyle("AIM", parent=B, fontSize=10.2, leading=14))
P("<b>Origin and review.</b> This report was written by an AI assistant (Claude) working in the project folder, at the request of the project lead: the text, the calculations, the code, the figures and the selection of references. "
  "The project lead read the whole document on 25 December 2026 and commented on it (24 comments); the changes made in response are in the revision log below. "
  "Apart from these comments, no person has checked the text line by line, and the interpretation has not been reviewed by a hydrologist. "
  "Every number can be traced to a file of the project (listed in the last section). Reference metadata (authors, journal, year, DOI) were checked against web search results of the publishers or indexes; "
  "the full text of most references was not read, and references that could not be checked are marked as unverified. "
  "Mitigation proposals are replays of past events with perfect knowledge of the future. They are not operating instructions.", NOTE)
P("Revision log", H2)
table([["Date", "Version and review", "Main changes"],
       ["21-24 Dec 2026", "Versions 1 to 4, AI draft. Not reviewed.", "First complete report, then additions (hybrid model on six systems, forecast chain, regulation texts)."],
       ["25 Dec 2026", "Version 5, AI. Added: lake inflows (names, measurements, checks), dry-year bias of the regional model, temporal validation of the calibration, correction of the low flows.", "Section 5.12 and section 6 (dry years)."],
       ["25 Dec 2026", "<b>Version 6. Review 1: whole document read by the project lead, 24 comments.</b>", "Aim and goals rewritten (ALPWATERS, three questions); strategies added to the limits; contents as a list; models A to G described in bullets, with the meaning of hindcast, equations of the calibration and of the hybrid model, and the role of each model stated; "
        "framework figure redrawn with every model connected; inflow list completed with the rivers that end up to 1 km from a lake (La Morges), coordinates of the prediction points; tables of sections 5.1 and 5.2 explained line by line; lake-balance figure redrawn at readable size; new section 5.13 (deficit of the lakes from gauged inflows). Open points raised in the review are listed in section 10."],
       ["to do", "Review 2: hydrologist", "-"]], [2.4 * cm, 6.3 * cm, 8.3 * cm])
P("Project: WL_management (Eawag). Version 6, 25 December 2026. Observations and final weather grids to 30 November 2026; discharge and level updated daily (last update 25 December 2026); preliminary grids and ICON-CH2-EPS forecasts from 23 to 30 December.", SM)
story.append(PageBreak())

# ------------------------------------------------------------------ summary
P("Summary", H1)
P("The project builds one tool for three questions: what is the state of every lake and river of Switzerland today (hydrology, including lake evaporation and river temperature); "
  "how much water would have to be stored to avoid a drought or a flood; and what would an operational version need. This report describes the models, how they were tested, "
  "four events replayed with the tool, the case of a country without lakes, and how to use the dashboard.")
P("Main results", H2)
bullets([
    "<b>Discharge at any river reach.</b> A gradient-boosted tree model driven by gridded rain and temperature predicts natural daily discharge at stations it has never seen with a median Nash-Sutcliffe efficiency (NSE) of 0.70 (test 2024-2026). With a local calibration on the station record the median is 0.81, and 0.86 when yesterday's measurement is used. Errors on the annual maximum and on low flows are about 30 % (strategy to lower them: below).",
    "<b>Water temperature at any river reach.</b> Root mean square error (RMSE) 1.52 deg C at unseen stations (median station 1.15 deg C), 0.83 deg C with local calibration. The model has no skill in telling where it is wrong.",
    "<b>Lakes.</b> A water balance (level, inflow, outflow, rain, evaporation) is solved for the major lakes; the weekly inflow is checked at ten lakes (median NSE 0.92). A mitigation module replays past events with other outflows within the rules of the BAFU fact sheets.",
    "<b>Four events.</b> A flood of Lake Biel in 2005 (volume above the alert thresholds reduced by 37 %), a low-water period of Lake Biel and the Aare in 2018 (32 % less volume below the thresholds), the low water of Lake Zurich in 2026 (4 % less, at the price of a lower lake) and the Lucerne flood of 2021, where no admissible action helps. The last case shows the limit of the tool.",
    "<b>Without lakes</b> the annual flood would be 17 to 49 % higher and the seven-day low flow 8 to 27 % lower at six stations downstream of lakes. Water temperature in summer would be about 3.6 deg C lower at the median station.",
    "<b>Two alternative models were tested and not adopted:</b> a neural network (NSE 0.69; 0.71 blended) and a hybrid physics model with learned parameters (as good as the tree model at the Thun outlet, worse at small stations, better on snow, glaciers and the response to rain).",
])
P("What the tool cannot do yet, and the strategy for each limit", H2)
table([["Limit", "Strategy"],
       ["Errors of about 30 % on the annual maximum and on low flows at an ungauged site. In a dry year the regional model overestimates the flow (2026: +14 %) and the deficit below Q347 is wrong by a factor 0.4 to 1.7 depending on the year, not on the site.",
        "<b>Peaks:</b> keep the tail correction (error -19 % to -9 %); check the rain input against rain gauges, because the grid underestimates snowfall (RhiresD documentation); train on all flood days (tested: small gain). "
        "<b>Low flows:</b> use the observed low-flow statistics at gauged sites; add gauges on the large ungauged inflows of the lakes (38 inflows larger than 30 km2 have none); quote the modeled deficit of an ungauged site as a range (about a factor 2.5); soil and groundwater memory features reduced the dry-year bias from +10 % to +4 % but did not improve the score, so they were not adopted."],
       ["The forecast chain runs daily but has not been scored: the archive holds two ICON runs (23 and 24 December 2026); the one-day check shows no gain over persistence at low flow.",
        "Run the chain every day and score it by lead time after two to four weeks, against persistence and climatology (script to write)."],
       ["Level 4 floods are not detected reliably (1 of 16 events in the 2024-2026 test; 41 % of events in 1999-2023 at the model threshold); the peak correction improves the size of peaks, not the warnings.",
        "Pool the events of all stations by return period to get enough events; warn on the probability that members exceed the threshold, and not on the control run; test a separate peak model for stations with more than ten level-3 events."],
       ["Only four events are replayed with the mitigation tool.",
        "Replay the ten largest floods and droughts of every lake (the dashboard already lists them) with one rule and report the statistics; begin with the lakes whose rule is complete (Lake Geneva, Lakes Biel and Zurich)."],
       ["Regulation rules are taken from the BAFU fact sheets and from the record; the full cantonal rules are not included.", "Ask the cantons and operators for the regulation texts (section 5.11); digitize the 1977 chart of Lake Zurich."],
       ["Thirty-three strongly regulated or diverted stations are outside the validated domain. For 27 of them the national model gives the mean flow within 20 % in only 26 % of cases.", "Learned operation (model H) on top of the natural flow, as for 27 stations (NSE 0.77); extend it to the remaining stations."],
       ["Discharge uncertainty is not usefully predicted (rank correlation 0.39 for discharge, 0.15 for temperature).", "Use the disagreement between the tree model and the hybrid model as a second measure (section 10)."]], [8.3 * cm, 8.7 * cm])
P("Contents", H2)
table([["1", "Goals"], ["2", "Data and common elements"], ["3", "Methods: the models A to H, with references"], ["4", "The modeling framework and chain"],
       ["5", "Results (5.1 to 5.16: discharge, temperature, lakes, hybrid model, forecast, peaks, regulation, inflows, deficit of the lakes and new stations of the Canton of Vaud, drought volume, short checks)"], ["6", "Validation, and how different systems are modeled"],
       ["7", "Illustrative events: floods and droughts with proposed mitigation"], ["8", "The case without lakes"], ["9", "How to use the dashboard"], ["10", "Next steps"], ["11", "References and files"]], [1.2 * cm, 15.8 * cm], head=False)
story.append(PageBreak())

# ------------------------------------------------------------------ 1 goals
P("1. Goals", H1)
P("<b>Main goal.</b> To evaluate the feasibility of an ALPWATERS website that integrates snow, rivers and lakes for Switzerland. The first step is to provide, for every lake, all the information on its tributaries: their names, which of them are measured, "
  "and the discharge and temperature of those that are not, estimated by a model. The benefit of the approach is evaluated with three questions:")
bullets([
    "<b>1. Hydrology.</b> Can discharge and temperature be given at any place, for every inflow of every lake, and not only where a gauge exists? (sections 5, 5.12 and 6)",
    "<b>2. Storage.</b> How much water must be stored to avoid a drought, with the residual flows that must remain in the rivers, and with the same tool to avoid a flood? (sections 5.13 and 7)",
    "<b>3. Operation.</b> What is needed to run it every day, with weather forecasts, tests, an archive and a dashboard that a non-specialist can read? (sections 5.9, 9 and 10)",
])
P("These three questions are the three objectives set at the start of the project on 20 December 2026, in this order of work: hydrology first, then flood storage, then drought storage, then the operational foundations. "
  "The aim written in the project file was a management tool that protects Swiss lakes against flood (first) and drought: a simple box model of each lake (inflow, outflow, hypsometry), driven by BAFU lake discharge and ICON rain, validated against observed levels, "
  "then extended to ICON forecasts to predict river discharge and lake level, to compare the level with the maximum acceptable level of each lake and to propose mitigation at the Swiss scale. "
  "The scope is all major Swiss lakes with one generic pipeline; a demonstration prototype of the whole chain is the deliverable.")
P("Switzerland regulates its large lakes to limit floods and to sustain low flows in the rivers downstream. Both tasks depend on water that is stored in lakes, snow, glaciers, soils "
  "and hydropower reservoirs, and both are under pressure from a changing climate. The project became national because the lakes are linked: "
  "the Aare passes through three lakes before Biel, the Limmat through two, and a decision at one lake changes the river downstream. Flood comes first in the order of work, because it needs the fewest "
  "assumptions about residual flows; drought follows.", B)
P("What this report does not claim", H2)
P("It does not claim that the mitigation shown could have been applied. Each replay assumes that the manager knew the weather 7 to 21 days ahead; real forecasts are less accurate. It does not claim "
  "that the models are right under a changed climate: the tree models are not constrained outside the observed range, and the hybrid model that is constrained was tested on one basin only.")

# ------------------------------------------------------------------ 2 data
P("2. Data and common elements", H1)
table([
    ["Source", "Content", "Use"],
    ["MeteoSwiss RhiresD, TabsD", "Daily rain and mean air temperature, 1 km grid, 1999 to 30 November 2026 (RprelimD for recent days). The product documentation states that RhiresD underestimates precipitation on snowfall days and at exposed sites.", "Forcing of all models; averaged over each catchment"],
    ["BAFU hydrological data", "Daily discharge (173 river stations used), lake level and outflow (major lakes), water temperature (stations and 18 lakes), alert thresholds, Q347, fact sheets of regulated lakes", "Training, validation, thresholds, rules"],
    ["BAFU catchments (EZG, about 9,100 of at least 5 km2)", "Area, altitude, nine altitude bands, slope, land cover", "Descriptors"],
    ["Glaciers (SGI2016)", "Glacier area per altitude band", "Ice melt, glacier descriptors"],
    ["BFE hydropower statistics", "Turbine capacity and reservoir volume per catchment", "Descriptors"],
    ["Karst map and CAMELS-CH", "Karst share, snow water equivalent (check), catchment attributes", "Descriptors, snow check"],
    ["Simstrat (Eawag, via Alplakes)", "Lake surface temperature 1 m", "Lake evaporation, river temperature below lakes"],
    ["GLAMOS", "Mass balance of reference glaciers, glacier volume change", "Glacier check, calibration term of the hybrid model"],
    ["Datalakes", "Lake morphology and hypsometry", "Lake area and volume"],
], [4.2 * cm, 8.2 * cm, 4.6 * cm])
P("Elevation-band snow and ice", H3)
P("Each catchment is split into nine altitude bands. The temperature of a band is the catchment mean plus 6.5 K per km of altitude difference. Precipitation is snow below 0 deg C, rain above 2 deg C, "
  "and a linear mix between. Snow melts at 3 mm per degree-day, ice at 6 mm per degree-day (referenced to 2,900 m). Potential evaporation follows Oudin et al. (2005), a temperature and radiation formula. "
  "Degree-day melt follows Hock (2003). These quantities are computed once and used by all models.")
P("<b>Open point (review comment):</b> why not take the temperature of the bands directly from ICON? ICON-CH2 has a 2 km grid with its own orography and would give a temperature for each band without the fixed gradient of 6.5 K per km "
  "(which fails in inversions). The weather input already switches by date: observed grids up to yesterday, preliminary grids for the last days, ICON members for the forecast days. "
  "A switch by source for the band temperature is possible, but the models were trained with the gridded observations (1999 to 2026) and the ICON archive of the project holds two runs, so the effect cannot yet be trained or tested; "
  "it is a test to run once weeks of ICON analyses are archived (band temperature from ICON against the lapse-rate temperature, both compared with the stations).")
P("Evaluation protocol", H3)
P("Every design choice is made on development data with spatial block cross-validation (eight blocks of neighboring stations, 1999-2023), so that a station is never predicted by a model that has seen it "
  "or its neighbors (Roberts et al., 2017). A test set (six other blocks, training to 2023, scored on 2024-2026) is opened rarely and its uses are counted. The LSTM tuning used a third split (four folds, trained to 2019, scored 2020-2023). "
  "The validated domain, called domain C, is the 140 of 173 river stations that are not strongly regulated or diverted. All scores are medians over stations unless stated otherwise.")
P("Scores", H3)
P("The Nash-Sutcliffe efficiency (NSE; Nash and Sutcliffe, 1970) compares the squared error of a model with the variance of the observations:")
eq(r"\mathrm{NSE}=1-\frac{\sum_t\left(Q_{\mathrm{obs}}(t)-Q_{\mathrm{mod}}(t)\right)^2}{\sum_t\left(Q_{\mathrm{obs}}(t)-\overline{Q_{\mathrm{obs}}}\right)^2}",
   "It is 1 for a perfect model and 0 for a model no better than the long-term mean of the station. "
  "It is dominated by high flows; we also report NSE of the logarithm of discharge, which emphasizes low flows. We do not use the Kling-Gupta efficiency (Gupta et al., 2009), "
  "whose zero is not a mean-flow benchmark (Knoben et al., 2019). Persistence (tomorrow equals today) scores 0.72 at one day, 0.38 at three days and 0.14 at seven days; the day-of-year climatology scores 0.07. "
  "A model must be read against these baselines.")
story.append(PageBreak())

# ------------------------------------------------------------------ 3 methods
P("3. Methods: the models", H1)
P("Eight model elements are described. A to E form the production chain. F and G are alternatives that were tested; H is a set of variants that did not help. The letters are those of page 5 of the workflow PDF. "
  "The code is in <font face='Courier'>src/</font>; a longer description is in <font face='Courier'>documents/2026-12-21_models_description.md</font>.")
P("A. Regional discharge model (production: Q v5)", H2)
desc([("Role of the model", "It gives the natural daily discharge (no lakes, no diversion, no hydropower operation) of every reach of Switzerland, with or without a gauge. "
       "It is run <b>without any measurement of discharge</b>: it behaves as if there were no gauge left in Switzerland. This is also how it is tested. At each gauged station the prediction comes from a model that has seen neither that station nor the stations of its spatial block, "
       "and it is compared with the measurement; the score is therefore the quality to expect at a place without a gauge. Each catchment is computed independently of the others, from its own weather and descriptors: no water is routed from upstream stations to downstream ones, and no station informs its neighbor."),
      ("Target", "The model predicts the square root of the specific discharge, that is the discharge divided by the catchment area (so that small and large catchments are comparable). The square root reduces the weight of floods in the fit:")])
eq(r"q=\frac{86.4\,Q}{A_{\mathrm{c}}},\qquad y=\sqrt{q}", "Q in m3/s, catchment area A_c in km2, q in mm per day.")
desc([("Method", "Gradient boosting (LightGBM, Ke et al., 2017): a sequence of small decision trees, each fitted to the errors that the previous trees left:")])
eq(r"\hat{y}(\mathbf{x})=\sum_{m=1}^{500}\eta\,f_m(\mathbf{x}),\qquad \eta=0.05",
   "x is the vector of inputs of the day; each tree f_m has at most 63 leaves and adds 5 % of its correction. Each tree sees only a random part of the days and of the variables, which stops it from fitting noise; only every third day is used for training, because consecutive days are almost identical.")
desc([("Inputs", "Rain and its exponentially weighted antecedent sums (1 to 90 days), air temperature, snow water equivalent and melt (whole catchment and by band), ice melt, potential evaporation and its sums, day of year, calendar flags "
       "(weekday, holidays; they capture residual operation) and the catchment descriptors, including the hydropower and glacier shares. One model serves all catchments; the descriptors tell it which catchment it predicts."),
      ("Why trees", "In large-sample hydrology, models that learn across many catchments with catchment attributes beat models calibrated one catchment at a time (Kratzert et al., 2019). Tree ensembles are cheaper to train than LSTM networks and were as accurate in our tests (section 5)."),
      ("Limits", "No conservation of water, no explicit state, no constraint outside the training range.")])
P("B. Local calibration (Q v5, local stage)", H2)
desc([("Role of the model", "At a gauged station, it corrects model A with the station's own record. It does not exist at an ungauged reach."),
      ("Calibration", "The residual of A is taken in logarithmic space, with a small constant to avoid the logarithm of zero:")])
eq(r"r(t)=\ln\left(Q_{\mathrm{obs}}(t)+\varepsilon\right)-\ln\left(Q_A(t)+\varepsilon\right)")
P("It is regressed (ridge regression, on calibration years only, at least three) on the level of the prediction, two seasonal harmonics of the day of year d and the working-week cycle w(t):", B)
eq(r"\hat{r}(t)=a_0+a_1\ln\left(Q_A(t)+\varepsilon\right)+\sum_{j=1}^{2}\left[b_j\sin\frac{2\pi j d}{365}+c_j\cos\frac{2\pi j d}{365}\right]+w(t)")
P("The calibrated discharge is then:", B)
eq(r"Q_B(t)=\exp\left[\ln\left(Q_A(t)+\varepsilon\right)+\hat{r}(t)\right]-\varepsilon")
desc([("Last measurement", "When the discharge of day t0 is known, the error that the calibrated model made on that day is")])
eq(r"e_0=r(t_0)-\hat{r}(t_0)")
P("and it is carried forward with a decay: for a later day t,", B)
eq(r"Q_B'(t)=\exp\left[\ln\left(Q_B(t)+\varepsilon\right)+\rho^{\,t-t_0}\,e_0\right]-\varepsilon,\qquad \rho=0.8",
   "The decay rho = 0.8 per day is the same for all stations (tested from 0.5 to 0.97 on 2024-2026). Yesterday's measurement therefore counts 80 % today and about 5 % after two weeks. "
   "A new measurement replaces the old error; the corrections do not add up.")
desc([("Hindcast, not forecast", "The scores 0.81 and 0.86 of section 5.1 are <b>hindcast</b> scores: the model is replayed over the past with the weather of each day taken as known (the observed grids). They do not include the error of a weather forecast. "
       "They are an upper limit of the skill of a forecast for the coming days; the forecast chain (section 4) uses ICON members instead of the observed weather and has not yet been scored (section 5.9)."),
      ("Daily operation at a gauged river", "This is the usual case: a new measurement every day. Each morning the chain (1) reads the BAFU measurement of the day before, t0; (2) computes the error e_0 that the calibrated model B made on t0, as a ratio in logarithmic space "
       "(model 10 m3/s, measured 12 m3/s: +20 %); (3) runs models A and B for today and the coming days with the weather of the day and the ICON members; (4) applies to each day the error e_0 multiplied by 0.8 for every day since t0 (table below). "
       "The next morning the new measurement gives a new error that replaces the old one. If the error persists from day to day the correction follows it; if it changes (a rain that the model missed), the correction follows with a delay of one day. "
       "The correction cannot know of a flood that starts tomorrow because of a rain that is wrongly forecast.")])
table([["Day, counted from the last measurement (t0 = yesterday)", "Today", "+1 day", "+2 days", "+3 days", "+4 days", "+5 days"],
       ["Share of the error of t0 that is applied (0.8 to the power of the days since t0)", "80 %", "64 %", "51 %", "41 %", "33 %", "26 %"],
       ["Example: error of t0 = +20 %; correction of the model", "+16 %", "+13 %", "+10 %", "+8 %", "+7 %", "+5 %"]], [6.2 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm, 1.8 * cm])
desc([("Measurements that are not daily", "(src/assimilation_spacing_test.py, 140 stations, July 2025 to November 2026, measurements thinned to one every k days, all phases averaged): median NSE 0.79 without measurement, "
       "0.87 with a measurement every day, 0.85 every 2 days, 0.83 every 3 and 5 days, 0.82 every 7 and 10 days and 0.81 every 14 days; the persistence of the same measurements falls from 0.67 to 0.35 (5 days) and 0.01 (14 days). "
       "The decay of 0.8 per day is close to the best value for every spacing (0.7 to 0.9; the NSE changes by less than 0.015), so one value is kept. The gain of the last measurement is therefore about +0.07 with daily data, +0.04 every 5 days and +0.01 every 14 days."),
      ("Reference", "The idea of a regional model followed by a station-specific correction is that of regionalization in operational hydrology, for which the Swiss reference is the PREVAH model with regionalized parameters (Viviroli et al., 2009).")])
P("C. Water temperature (production: T v3)", H2)
desc([("Method", "A second LightGBM model on air temperature, snow, discharge where known, catchment descriptors, a glacier melt proxy, hydropower, and the Simstrat 1 m temperature of the outermost upstream lake; monotone in air temperature."),
      ("National version", "It drops discharge, hydropower and karst, which are not known everywhere, and is applied to ungauged reaches. A seasonal harmonic regression of the residual is the local calibration."),
      ("Why machine learning", "Feigl et al. (2021) found tree and neural models better than linear regression and than air2stream (Toffolon and Piccolroaz, 2015) in ten Austrian catchments; Rahmani et al. (2021) showed that an LSTM with streamflow as an input is very accurate in 118 US basins; "
       "Padron et al. (2025) forecast temperature at Swiss stations with deep-learning models."),
      ("Limits", "Our model is statistical and has no heat budget; the dependence on discharge is used only locally.")])
P("D. Lake water balance", H2)
P("The volume balance is solved for each lake from the measured level h and outflow, the rain P from the grid, and the evaporation E from a bulk formula "
  "(Livingstone and Imboden, 1989; as in Simstrat, Gaudard et al., 2019) with the Simstrat 1 m temperature and MeteoSwiss station data:", B)
eq(r"Q_{\mathrm{in}}=Q_{\mathrm{out}}+A\,\frac{dh}{dt}+(E-P)\,A", "Q_in is the inflow of the rivers, Q_out the outflow, A the lake area, dh/dt the change of level.")
desc([("Inflow", "It is the sum of the gauged tributaries and the model A flow of the ungauged remainder. Where the outflow is not gauged, the balance reconstructs it."),
      ("Skill", "Evaporation is uncertain by about 30 %. Weekly inflow NSE is 0.71 to 0.96 at ten lakes (median 0.92).")])
P("E. Mitigation replay and optimizer", H2)
desc([("Replay", "Model D is replayed with a changed outflow. The outflow follows the simulated level through a slope dQ/dh specific to each lake (response time 3 to 60 days), is limited by the outlet capacity and by the rules of the BAFU fact sheets "
       "(Brienz curve, Lucerne residual and maximum outflow, minimum levels, the Murgenthal limit), and is routed downstream with fixed travel times. Murten, Neuchatel and Biel form one reservoir with one lever (the Port weir at Biel)."),
      ("Optimizer", "For each lever lake it chooses a change of outflow (m3/s), a start and a duration, to minimize the water volume above the alert thresholds (flood) or below the low-water thresholds (drought) at the stations of the system, "
       "with a penalty on the volume of water moved and, for droughts, on lake levels below their limit. One constant change of outflow per lever lake and a common start and duration are searched by coordinate descent with random pair moves."),
      ("Code", "The optimizer is the dashboard's own JavaScript, run outside the browser to produce the numbers of section 7.")])
P("F. LSTM (not adopted)", H2)
desc([("Method", "A long short-term memory network (Hochreiter and Schmidhuber, 1997) in PyTorch reads one year of daily rain, temperature, snow, evaporation and ice-melt inputs with the catchment descriptors (128 cells; loss on the last 185 days of each 365-day window), "
       "after Kratzert et al. (2018, 2019). Three networks with different settings are averaged; settings were chosen on the separate SELECT split."),
      ("Result", "NSE 0.69 alone, 0.71 blended with A at 30 %; extremes are not better (Frame et al., 2022, also found that an LSTM stays accurate on extremes, but that mass-balance constraints lowered the skill). "
       "The gain of 0.014 is the size of the noise from the choice of blocks, so the production model is unchanged.")])
P("G. Hybrid physics model with learned parameters (not adopted)", H2)
desc([("Rationale", "From a scientific viewpoint, and not from a fit viewpoint, the best method is one that conserves water and energy, has explicit states, and learns its parameters across catchments from their descriptors. "
       "This is differentiable parameter learning (Tsai et al., 2021; reviewed by Shen et al., 2023)."),
      ("Two parts", "The <b>physics</b> is a set of equations written by hand, solved each day for nine altitude bands b of the catchment (band temperature T_b = catchment mean plus 6.5 K per km); every step conserves water. "
       "The <b>learned</b> part is only the choice of the parameters of these equations (named below) from the descriptors of the catchment.")])
P("Physics, step 1: snow", H3)
eq(r"s_b=\mathrm{clip}\left(\frac{T_s+1-T_b}{2},\,0,\,1\right),\qquad P^{\mathrm{snow}}_b=s_b\,p_c\,P_b",
   "Share of the precipitation that falls as snow (all snow below T_s - 1, none above T_s + 1); p_c is a correction of the precipitation.")
eq(r"M_b=\min\left(\mathrm{SWE}_b,\ \mathrm{DDF}\cdot\max(0,\,T_b-T_m)\right),\qquad \mathrm{DDF}=d_s\left[1+d_a\sin(\mathrm{season})\right]",
   "The snow store SWE grows by the snowfall and loses the melt M (degree-day method; Hock, 2003; d_s melt factor, d_a its seasonal amplitude, T_m melt threshold).")
P("Physics, step 2: glacier ice", H3)
eq(r"M^{\mathrm{ice}}_b=d_i\,\max(0,\,T_b-T_m)\,\exp\left(-\frac{\mathrm{SWE}_b}{20\ \mathrm{mm}}\right)",
   "On the glacier share of the band, ice melts where the snow has gone (d_i ice melt factor). Snow that survives to 1 October becomes glacier storage.")
P("Physics, step 3: soil (in the manner of HBV; Seibert and Vis, 2012)", H3)
eq(r"W=P^{\mathrm{rain}}+M,\qquad r=W\left(\frac{\mathrm{SM}}{\mathrm{FC}}\right)^{\beta},\qquad \mathrm{ET}=\mathrm{PET}\cdot\min\left(1,\ \frac{\mathrm{SM}}{\mathrm{LP}\cdot\mathrm{FC}}\right)",
   "The water W (rain and melt) fills the soil store SM of capacity FC; the runoff r grows with the filling (exponent beta); evaporation ET follows the potential evaporation PET and the filling (limit LP). What exceeds FC spills to the groundwater.")
P("Physics, step 4: groundwater", H3)
eq(r"q_0=k_0\max(0,\,s_1-\mathrm{UZL}),\qquad q_1=k_1 s_1,\qquad q_2=k_2 s_2,\qquad Q_{\mathrm{nat}}=q_0+q_1+q_2",
   "A fast store s_1 receives r, the spill and the ice melt; it drains by a quick flow q_0 above the threshold UZL and by a slower flow q_1. It percolates min(perc, remainder) to a slow store s_2, which drains by q_2. Q_nat is the natural discharge of the catchment.")
P("Physics, step 5: hydropower reservoir", H3)
eq(r"S=\min\left(f_r\,Q_{\mathrm{nat}}\,\mathbf{1}_{\mathrm{summer}},\ V_{\max}-V\right),\qquad R=k_r\,V\,\mathbf{1}_{\mathrm{winter}},\qquad Q=Q_{\mathrm{nat}}-S+R",
   "A reservoir of volume V stores a share f_r of the summer runoff (up to the capacity of the catchment) and releases the share k_r of its content in winter. Q is the discharge that the station sees. The glacier mass balance is a by-product that can be compared with the observations.")
P("What is learned", H3)
eq(r"\boldsymbol{\theta}=\boldsymbol{\theta}_{\min}+\left(\boldsymbol{\theta}_{\max}-\boldsymbol{\theta}_{\min}\right)\,\sigma\left(\mathrm{NN}(\mathbf{a})\right)",
   "A small neural network NN (two hidden layers of 48 units) maps the 28 static descriptors a of the catchment to the 17 parameters theta = (p_c, T_s, T_m, d_s, d_a, d_i, FC, beta, LP, k_0, UZL, k_1, perc, k_2, f_r, k_r and a precipitation gradient). "
   "The sigmoid keeps each parameter in a physical range between theta_min and theta_max.")
desc([("Training", "The whole chain (descriptors to parameters to discharge) is written in PyTorch and trained by gradient descent on the discharge of 125 stations, excluding the Aare to Thun and the years 2003, 2011, 2015, 2018 and 2022 (warm and dry). "
       "A declared glacier term is added to the loss: the national mean annual mass balance of the GLAMOS reference glaciers (2010-2023 mean -1.18 m w.e. per year, geodetic -1.0) for training catchments with more than 3 km2 of ice. "
       "Nothing else is learned: states and fluxes obey the equations above, and the network only chooses the parameters, so that it can also do it for a catchment without a gauge. Lakes are solved by water balance with a fitted outflow rule (level, inflow, season; monotone)."),
      ("Test", "The Aare to Thun (section 5.5). A first version accumulated snow without limit and was corrected with the firn rule; a second had a glacier bias of -1.76 m w.e. per year, corrected with a precipitation gradient and the declared glacier term.")])
P("H. Variants for extremes (dropped)", H2)
P("Weighting of extreme days, other transformations of discharge, and larger trees changed the median error on the annual maximum between 24.0 and 27.2 % (model A: 25.3 %) and on low flows between 21.2 and 23.6 % (A: 22.2 %) on development data. No gain.")
P("Two model families together", H3)
P("A tree model and a hybrid model fail differently. The tree model is accurate where it has seen similar conditions and is unconstrained elsewhere; the hybrid model respects mass but carries structural errors (low flows, glacier melt). "
  "In the proposed use, the tree model gives the best estimate of the present state and the national maps (fast); the hybrid model is used for scenarios (no lakes, another regulation, a warmer climate) and its disagreement with the tree model serves as quality control. "
  "This is a proposal, not yet built.")
story.append(PageBreak())

# ------------------------------------------------------------------ 4 chain
P("4. The modeling framework and chain", H1)
P("The framework has one national model and several layers around it, each added to remove one identified weakness. Model A gives the natural flow of every reach from weather and catchment descriptors. "
  "Model B corrects it where a record exists. Model D solves the lakes. Model C gives water temperature. Model H learns the operation of regulated stations on top of A. "
  "The hybrid model G, which has physics (snow, glaciers, soil, groundwater, reservoir) with parameters learned by a network, is used as a cross-check and for scenarios, not as the production predictor, "
  f"because it is less accurate on discharge in every basin tested (section 5.8). {R('framework_models_reviewed')} shows the layers and what each is used for.")
fig("framework_models_reviewed.png", "The modeling framework. Inputs (blue), models in production (green), models used as a scenario tool or add-on (yellow) and products (red). Arrows show which output feeds which model; the dashed arrow is used only where the data exist.", maxh=15 * cm)
P(f"The operational chain ({R('framework_forecast')}) runs once a day after the 00 UTC ICON run. It archives the 21 members, updates the observations and the preliminary weather grids, runs model A for every member, "
  "calibrates with the station record and the last measurement, routes the members through the lakes, and then applies the peak correction and the alert rules (section 5.10). "
  "The same model A runs for all 9,129 catchments for the map; there is no calibration at ungauged reaches.")
fig("framework_forecast.png", "The daily operational chain and its outputs.", maxh=9.5 * cm)
P("The modeling chain", H2)
fig("report_chain.png", "The modeling chain. Data (blue) are prepared (green) and enter the models A to E; the products (red) are the dashboard, the storage needed and the mitigation proposals. Dashed boxes: tested but not adopted (F, G), or not yet built (ICON forecasts).")
P("Reading the chain from left to right: gridded weather and catchment descriptors give the natural discharge of every reach (A). Where a gauge exists, the station record corrects A (B). "
  "The lakes receive the discharge of their tributaries and are solved by water balance (D), with evaporation from the Simstrat surface temperature. The replay and optimizer (E) change the outflow of a lake and propagate it downstream. "
  "River temperature (C) is computed separately, from air temperature and the lake temperature of Simstrat, because the heat budget is not modeled. "
  "The products on the right are those of the dashboard (section 9).")
P("Where the models are used", H3)
table([["Product", "Models", "Status"],
       ["Map of discharge and temperature, 9,100 reaches", "A, C", "in the dashboard"],
       ["Station pages with calibration (observation and model)", "A, B, C", "in the dashboard"],
       ["Lake level, inflow, outflow, balance", "D", "in the dashboard"],
       ["Ten largest floods and droughts of a site, with mitigation", "D, E", "in the dashboard"],
       ["Storage needed per lake and per year (flood and drought)", "D, A", "figures and tables"],
       ["5-day forecast with ICON-CH2-EPS (140 stations, 11 lakes, 9,129 catchments)", "A, B, D with forecast weather; peak correction and alerts", "daily job and dashboard card; not yet scored by lead time"],
       ["Scenarios (no lakes, other regulation)", "G (planned), A and C (indicative)", "tested on one basin"]], [8 * cm, 4.5 * cm, 4.5 * cm])
fig("national_hydrology_maps.png", "Natural daily discharge of 9,129 Swiss catchments of at least 5 km2 from model A (v5), 1999-2025: mean, flood, low flow and seasonality maps.", maxh=11 * cm)
story.append(PageBreak())

# ------------------------------------------------------------------ 5 results
P("5. Results", H1)
P("5.1 Discharge at unseen stations", H2)
P("Each line of the table is a way of estimating the discharge of the same 140 stations over 2024-2026; the lines differ in how much of the station's own data they use. "
  "<b>Climatology</b> gives, for each calendar day, the mean of the same day over the past years. <b>Persistence</b> says that the discharge in 1, 3 or 7 days equals the last measurement; it needs a measurement and is the benchmark of a forecast. "
  "A model is useful where it beats these two lines. NSE is 1 for a perfect model and 0 for a model no better than the long-term mean.")
table([["Line", "What it is", "Uses data of the station?", "NSE, median"],
       ["Day-of-year climatology", "mean of the calendar day over the past years", "its history", "0.07"],
       ["Persistence, 1 / 3 / 7 days", "the last measurement, kept constant", "the last measurement", "0.72 / 0.38 / 0.14"],
       ["A. Regional model", "the model at a place without a gauge: the station is not in the training", "none", "0.70"],
       ["B. Local calibration", "A corrected with the history of the station (hindcast)", "its history", "0.81"],
       ["B + last measurement", "B and the measurement of the day before, fading with 0.8 per day (hindcast)", "history and last measurement", "0.86"],
       ["F. LSTM ensemble", "neural network instead of trees (reference LightGBM of the same run: 0.684)", "none", "0.692"],
       ["F blended with A at 30 %", "70 % A and 30 % LSTM", "none", "0.705"]], [3.6 * cm, 6.6 * cm, 3.4 * cm, 3.4 * cm])
P("Regional discharge in ungauged basins is in the range of published values for large-sample studies (median NSE 0.69 for the LSTM in 531 US basins, Kratzert et al., 2019); the catchments, periods and designs differ, so the comparison gives orders of magnitude and no ranking. "
  "Errors on extremes are about 31 % for the annual maximum and 29 % for the low flow (5 % quantile).")
fig("regional_v3_cv.png", "Spatial cross-validation of the regional discharge model (earlier version v3; production v5 scores 0.70 on the test set).", maxh=6.5 * cm)
P(f"{R('report_river_calval')} shows four stations of the cross-validation (glacier-fed, median, weaker, large river) with the regional model, which has not seen the station, and the locally calibrated model. "
  "The quantile-quantile plots compare the distribution of daily discharge: where the orange line leaves the diagonal, the regional model has a bias at that flow level. For the glacier-fed Massa the regional model overestimates the low winter flows by a factor of about 5 (the calibration removes it) and underestimates the summer maximum. "
  "At the Rhone at Chancy, below Lake Geneva and with hydropower in the basin, the regional model (natural flow) does not reproduce the daily operation, and the NSE is 0.18; this is the type of station for which the calibration matters. "
  f"{R('report_river_scores')} gives the distribution of the scores over the 140 stations.")
fig("report_river_calval.png", "Hydrographs (2020-2022, left) and quantile-quantile plots of daily discharge (all years, right) at four stations of domain C. Black: observed; orange: regional model for a station not used in training; green: after local calibration.", maxh=14 * cm)
fig("report_river_scores.png", "Distribution of the scores of the 140 stations of domain C: NSE, NSE of the logarithm (low flows) and error of the mean flow, for the regional model (orange) and after local calibration (green).", maxh=5.5 * cm)
P("5.2 Water temperature", H2)
P("Same reading for temperature, with the root mean square error (RMSE, in deg C; lower is better). Persistence needs yesterday's measurement; the regional model needs none.")
table([["Line", "What it is", "Uses data of the station?", "RMSE (deg C)"],
       ["Day-of-year climatology", "mean of the calendar day over the past years", "its history", "1.79"],
       ["Persistence, 1 day / 7 days", "the last measurement, kept constant", "the last measurement", "0.62 / 1.51"],
       ["C. Regional model at unseen stations", "the model at a place without a gauge (median station in brackets)", "none", "1.52 (1.15)"],
       ["C, version for all reaches", "same without discharge, hydropower and karst, which are not known everywhere", "none", "1.66"],
       ["C + local calibration", "C corrected with the history of the station", "its history", "0.83"],
       ["C + local calibration and last measurement", "and the measurement of the day before", "history and last measurement", "0.51"]], [4.2 * cm, 6 * cm, 3.4 * cm, 3.4 * cm])
P("Published values are 0.55 deg C for tree and neural models trained at the same station (Feigl et al., 2021), 0.69 deg C for an LSTM at data-rich US basins (Rahmani et al., 2021) and 1.15 to 1.47 deg C for a Swiss deep-learning forecast at unseen stations (Padrón et al., 2025). "
  "Our regional value is comparable to the latter. In summer (June to August) the regional error is 2.1 deg C; calibration reduces it to 0.9 deg C.")
P(f"{R('river_temperature_cv')} shows the spatial cross-validation of the temperature model (version with discharge as an input, used to compare descriptor sets): predicted against observed temperature at stations left out of the training, and the distribution of the station errors. The dashboard shows the same comparison for the final model (Figure {ORDER.index('report_dash_temperature') + 1}).")
fig("river_temperature_cv.png", "Spatial cross-validation of the temperature model with discharge as an input (version used for the comparison of descriptor sets).", maxh=5.5 * cm)
P("5.3 Lakes", H2)
fig("lake_balance_zoom.png", "Weekly inflow to ten lakes, 2022-2026: computed from the water balance (blue) and gauged tributaries plus model A (orange). The NSE is for the whole record 1999-2026.", maxh=19 * cm)
P(f"{R('lake_balance_zoom')} compares, for ten lakes, the inflow computed from the water balance (measured level and outflow, rain and evaporation) with the sum of the gauged tributaries and the model A flow of the ungauged remainder (weekly). "
  "Weekly NSE is 0.71 to 0.96 (median 0.92); the mean inflow differs by -12 % to +5 % (Lake Zurich -12 %, Lake Thun -11 %: the ungauged part of these basins is underestimated). The Lake Geneva balance was the first test (NSE 0.87); for lakes without an outflow gauge the outflow is reconstructed from the balance.")
P(f"The second lake test is the outflow rule used by the mitigation module ({R('lake_policy_model')}): outflow predicted from level, season and level trend, with five-fold cross-validation by year (1985-2026). "
  "NSE is 0.83 to 0.96 for six of the lakes, 0.74 for Lake Biel and only 0.56 for Lake Geneva, where the level alone says little about the outflow. "
  "The mitigation results of section 7 therefore have the least support for Lake Geneva, which is not among the four events.")
fig("lake_policy_model.png", "Outflow of eight lakes predicted from level, season and level trend against observed outflow (five-fold cross-validation by year).", maxh=8 * cm)
P("5.4 LSTM tuning", H2)
P("On the tuning split, LightGBM scored 0.723 and single LSTMs 0.62 to 0.64; the ensemble of three LSTMs 0.679; a blend with 30 % LSTM 0.729. On the test period (second use of the test set for the LSTM) the blend was better than the tree model at 100 of 140 stations, "
  "but extremes were not improved and low flows were worse (30 % against 25 %). The gain equals the noise from the block choice (0.014). The production model was left unchanged.")
P("5.5 Hybrid model on the Aare to Thun", H2)
table([["NSE, warm dry years / 2024-26", "A (LightGBM)", "G (hybrid)"],
       ["Aare at Thun, lumped", "0.81 / 0.82", "0.82 / 0.83"], ["Aare at Thun, through the lakes", "0.81 / 0.82", "0.76 / 0.78"],
       ["Ringgenberg (Brienzersee outflow)", "0.69 / 0.70", "0.62 / 0.69"], ["Lutschine", "0.89 / 0.91", "0.83 / 0.86"], ["Kander", "0.84 / 0.88", "0.76 / 0.80"],
       ["125 other stations", "0.84 / 0.84", "0.70 / 0.73"],
       ["Loss of skill from training years to warm dry years", "-0.039", "-0.028"], ["Low flows, median bias", "+14 %", "+35 %"]], [8 * cm, 4.2 * cm, 4.2 * cm])
P(f"{R('hybrid_aare_thun')} shows hydrographs, snow, glacier and lake checks. Checks against independent data, which the tree model cannot pass: the snow water equivalent of CAMELS-CH (correlation 0.97 to 0.99 for the hybrid against 0.42 to 0.44 for the degree-day input of the tree model; April ratio 0.85 to 1.04 against 2.7 to 3.3); "
  "the glacier mass balance of GLAMOS (Thun basin -0.92 m w.e. per year, observed -1.07; v2 without the glacier term -1.76); the response to +10 % rain (the hybrid never gives less water, the tree model does on 1 to 4 % of days) and to +2 K "
  "(volume +1 to +11 % for the hybrid, -2 to -8 % for the tree model; runoff 4 to 9 days earlier). "
  "<b>Reading:</b> the hybrid is not better on discharge, better on process checks; the production model is unchanged. The glacier term is a declared calibration against an independent dataset, so the glacier result is not a blind validation.", B)
fig("hybrid_aare_thun.png", "Hybrid model on the Aare to Thun: hydrographs, snow and glacier checks, lake rules and response to a changed climate.", maxh=11 * cm)
P("Further tests of the hybrid model (2026-12-23)", H3)
table([["NSE 2024-26 (all variants combined: dynamic glacier, release rule, log loss)", "Result"],
       ["Rhone: Brig / Sion / Branson / Porte du Scex / Lake Geneva", "0.89 / 0.62 / 0.68 / 0.51 / 0.24"],
       ["Rhone, other stations: median NSE, log NSE, low-flow bias", "0.75, 0.80, 37 % to 30 %"],
       ["Reuss: Seedorf / Lake Lucerne", "0.79 / 0.86"],
       ["Reuss, other stations: median NSE, log NSE, low-flow bias", "0.74, 0.78, 43 % to 33 %"],
       ["Aare: Thun / Brienzwiler / Goldswil / Thun through the lakes", "0.82 / 0.28 / 0.69 / 0.79"],
       ["Aare, other stations: median NSE, log NSE, low-flow bias", "0.73, 0.79, 42 % to 37 %"]], [11 * cm, 5.4 * cm])
P("Three changes were tested on the Aare, the Reuss and the Rhone. A dynamic glacier extent (ice area follows volume, started in 1999 from the cumulative national mass balance, updated each 1 October) "
  "and a release rule for storage plants (release capped by the turbine capacity from the plant data, weekend reduction learned, 0.57 to 0.89) were kept; a lower weight on the glacier term was dropped. A loss on the logarithm of discharge reduces the low-flow bias. "
  "The gains do not add in NSE but they add in log NSE and low flows, and the response to +2 K becomes more realistic (volume at Porte du Scex +7.6 % to +4.1 %). "
  "<b>Reading:</b> the hybrid model remains a scenario tool, not the production model; the Reuss and the Rhone confirm the Aare result in a second and third region, and the weak points are the same (low flows, heavily regulated stations such as Brienzwiler and Lake Geneva).", B)
P("5.6 Station-by-station quality", H2)
table([["Median over stations, test 2024-26", "Regional", "Calibrated", "Climatology", "Persistence"],
       ["Discharge KGE (140 stations)", "0.64", "0.82", "0.12", "0.86"], ["Discharge NSE", "0.70", "0.82", "0.07", "0.72"],
       ["Water temperature RMSE, deg C (69 stations)", "1.14", "0.77", "1.79", "0.62"]], [7 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm, 2.4 * cm])
P("One sheet per station (140 discharge, 69 temperature) is in documents/station_sheets_Q.pdf and station_sheets_WT.pdf, and the same scores are in the dashboard. The test period 2024-2026 is the same for all models. "
  "Persistence (the measurement of the day before) beats both models at a one-day lead time and is not available beyond it. Flood peaks are underestimated (median -19 to -28 %): detection (POD) is 0.64 at danger level 2, 0.53 at level 3 and 0.38 at level 4 for the calibrated model, with false-alarm ratios of 0.36, 0.51 and 0.70. "
  "Scores by forecast lead time need weeks of archived ICON runs.", B)
P("5.7 Maximum admissible rain", H2)
P("The regional model was driven with the observed weather of nine years (2001 to 2025, one start on the 15th of each month) plus an added rain of 0 to 350 mm spread over 1 to 5 days, and the peak was compared with the model-scale thresholds of danger levels 2 to 4 (FOEN thresholds scaled by the ratio of the model median annual maximum to the FOEN HQ2). "
  "For level 3 the median station tolerates 125 mm in 2 days in January, 74 mm in May and 49 mm in June (10th percentile of the starting situations); 122 of 136 stations have an admissible value below the largest 2-day rain observed in 2000 to 2025. "
  "<b>Limits:</b> the June minimum is driven by wet starting conditions in a few sampled years; for large lake-fed rivers some starting situations already exceed the threshold; the tree model saturates at extremes, so level 4 is least reliable. Files: data/Level2/max_rain/.", B)
fig("max_rain_by_month.png", "Admissible 2-day rain (10th percentile of starting situations) by month for danger levels 2, 3 and 4: median and 10 to 90 % range of stations.", maxh=5.5 * cm)
P("5.8 The hybrid model on six systems", H2)
syn = pd.read_csv(ROOT / "data/Level2/hybrid/synthesis_gd_hr_lq_go.csv").set_index("system"); old = pd.read_csv(ROOT / "data/Level2/hybrid/synthesis_gd_hr_lq.csv").set_index("system")
rws = [["System", "Gauges left out", "NSE hybrid", "NSE LightGBM", "Other stations: hybrid", "Glacier bias before (m w.e. per year)", "after"]]
for n_, r_ in syn.iterrows():
    rws.append([n_, int(r_.gauges), f"{r_.hybrid_nse:.2f}", f"{r_.lightgbm_nse:.2f}", f"{r_.others_hybrid_nse:.2f}", "" if pd.isna(old.loc[n_].glacier_bias_m_we_yr) else f"{old.loc[n_].glacier_bias_m_we_yr:+.2f}", "" if pd.isna(r_.glacier_bias_m_we_yr) else f"{r_.glacier_bias_m_we_yr:+.2f}"])
table(rws, [3.2 * cm, 2 * cm, 2 * cm, 2.4 * cm, 2.6 * cm, 3 * cm, 1.4 * cm])
P("The hybrid model was trained and tested on six systems, always with the gauges of the test basin left out (2024-2026). Its median NSE at the other stations is 0.72 to 0.75 against 0.84 for the tree model; "
  "at the target gauges it is better in the Rhone and the Alpine Rhine, equal in the Aare and the Reuss, and worse in the Limmat and the Ticino. Where hydropower is large (the Ticino and Maggia, 98 to 108 % of the natural flow; "
  "the Alpine Rhine, 523 %), the release rule is not enough and low flows are overestimated by 20 to 300 %. "
  "The glacier mass balance was too negative by 0.6 to 0.7 m w.e. per year in the Reuss, the Limmat and the Alpine Rhine because the extent tuned on the Aare overshoots melt elsewhere. "
  "The glacier term of the loss now uses the national mean balance of the GLAMOS reference glaciers plus a correction per catchment (observed geodetic balance of its glaciers minus the national mean over the same years, for 47 to 48 training catchments), "
  "and catchments with glacier data but no discharge enter the glacier term only. The mean absolute bias fell from 0.44 to 0.16 m w.e. per year while discharge scores changed little (Limmat gauge 0.63 to 0.52, Rhone 0.56 to 0.67). "
  "The glacier test is partly independent only: the gauged catchments are left out of training, but their glaciers neighbor trained ones.")
P("<b>Blend with the tree model.</b> For each gauge left out, a weight of the hybrid (0 to 1) was chosen on 1999-2023 and the blend scored on 2024-2026. A common weight of 0.25 (median of the gauge weights) gives a median NSE of 0.733 and a log NSE of 0.738 over 34 gauges, against 0.723 and 0.727 for the tree model alone and 0.65 and 0.63 for the hybrid alone; with a weight chosen per gauge, 0.741 and 0.747. "
  "The gain is about 0.01 in NSE, equal to the noise, and larger for gauges with hydropower above 50 % of the natural flow (0.75 against 0.74). The blend is therefore not adopted for production; the hybrid stays a scenario tool.")
P("<b>Joint national test.</b> The 140 stations were split into four spatial blocks; for each block a network trained on the other three was scored on 2024-2026 (three seeds), so every station is scored once while left out. The median NSE is 0.61 for the hybrid against 0.68 for the tree model (log NSE 0.68 against 0.74); the hybrid is better at 28 % of the stations, and closest where hydropower is above 50 % of the natural flow (0.71 against 0.75) and in the largest block (0.66 against 0.76). "
  "The glacier balance has a mean bias of +0.12 m w.e. per year at 45 gauged glacier catchments, snow correlates 0.96 with CAMELS-CH, and the response is physical: +10 % rain gives +13.6 % volume and never less water on any day, +2 K gives -4.1 % volume (tree model -8.0 %). The hybrid is therefore kept as the scenario model.")
P("<b>National scenario maps.</b> Networks trained on all 140 stations (3 seeds) were applied to the 9,129 catchments with the national weather arrays (1999-2026; 4.5 min per three runs). The reference run reproduces the mean flow of the tree model within 16 % for 80 % of the catchments (median ratio 0.97). A warming of +2 K lowers the median mean flow by 5 %, raises winter flow (DJF) by 15 % where snow is replaced by rain (Alps and Jura) and lowers summer flow (JJA) by 13 %; low flow (Q95) rises in the Alps and falls on the Plateau. +10 % rain raises the mean flow by 8-18 %. These are sensitivities of a mass-conserving model with no feedback from vegetation or regulation, not forecasts of climate change.")
fig("hybrid_national_scenarios.png", "Hybrid model on all catchments: change of flow for +2 K and +10 % rain, and simulated glacier balance.", maxh=9 * cm)
fig("hybrid_synthesis.png", "Hybrid model on six systems: NSE at the gauges left out and glacier bias before and after the geodetic term.", maxh=6 * cm)
P("5.9 The daily forecast: first checks", H2)
P("Run 2026-12-24 00 UTC: all steps worked (BAFU update, preliminary grids, archive, station forecast with 21 members, 11 lakes, 9,129 catchments). No station has a member above its level 2 threshold in the next five days. "
  "The nowcast over December (observed preliminary weather against BAFU) has a median bias of +14 % for the raw model and +16.5 % after calibration, and an NSE of 0.53 with the last measurement. "
  "The first lead-time check compares the forecast of 23 December for 23 December with the observation at 138 stations: the median absolute error is 29.6 % for the raw model, 11.8 % corrected and 10.8 % for persistence. "
  "The corrected forecast therefore does not beat persistence at one day at low flow, as expected. The lake routing was tested with perfect inflow (2024-2026): at lead times of 1 to 5 days it beats persistence for nine of the twelve lakes by 20 to 60 % (for example Lucerne 0.013 / 0.028 / 0.040 m against 0.024 / 0.058 / 0.080 m). "
  "Lake Zurich and Lake Thun, whose outflows follow operating rules that the fitted rule does not capture, were worse than persistence; the routed level change is now shrunk towards persistence by a factor fitted on 2020-2023 (0.33 and 0.09), which brings them to the level of persistence (no gain). "
  "Lake Biel is added: it receives the outflow of Lake Neuchatel (routed member by member), the Aare at Hagneck and the Suze, and shares the Port weir with Neuchatel and Murten; its routing equals persistence at one day and is 6 to 12 % worse at three to five days (shrinkage 0.28), so its forecast is shown but should be read as persistence. "
  "<b>Learned level change.</b> A second approach needs no operating rules: for each lake a LightGBM predicts the level change k = 1 to 5 days ahead from the last level and its changes (1, 3, 7 days), the inflow of the last days and of the forecast days, season, weekday and lead (src/lake_operation_learning.py). It was tested with rolling origins, each test year predicted from earlier years only, with perfect inflow. In 2024-2026 it beats persistence for all twelve lakes at 3 to 5 days (for example Lake Zurich 0.032 / 0.042 m at 3 / 5 days against 0.041 / 0.055 m; Lake Thun 0.037 / 0.048 against 0.046 / 0.057; Lake Maggiore 0.061 / 0.088 against 0.140 / 0.190) and the fitted rule at all lakes except at one day for Lucerne and Geneva; the picture is the same in 2015-2023. The forecast now uses the learned level change; the level of the fitted rule is kept in the column level_rule_m. The inflow forecast adds error that this test does not include. "
  "One page per lake with the test results is in documents/lake_sheets.pdf. The national forecast is completed by replacing the natural flow with the station chain at the 140 gauged catchments, and a map compares the largest forecast value with the 99th percentile of the simulation of 1999-2025 (the figure below).")
fig("lake_learning_noq.png", "Level error of the lake forecast against lead time, 2024-2026, perfect inflow: persistence, holding the last outflow, the fitted rule (with outflow correction and shrinkage), and the learned outflow and level change.", maxh=7 * cm)
fig("national_forecast_2026122400.png", "National forecast of the 24 December 2026 run: 5-day maximum of the p90 (left) and of the highest member (right) over the 99th percentile of the simulated daily flow 1999-2025, natural flow of 9,129 catchments.", maxh=7 * cm)
P("<b>Search for a better regional model (v6).</b> The v5 protocol keeps every third day, which drops two thirds of the flood days. Variants with all days above the station's 90th percentile, a weight on the 99th percentile, bigger trees, a quantile objective and six random hyperparameter sets were compared on the development years (spatial blocks, 1999-2023). Bigger trees with all flood days were the best (NSE 0.758 against 0.738; error of the annual maximum -5.0 % against -8.4 %; log NSE unchanged); a weight on extremes reduced the peak error to -2.3 % but lowered log NSE (0.752 against 0.780) and the lower quartile of NSE (0.475 against 0.542); the quantile objective failed (NSE 0.60). On the test years (6 blocks, opened once for the base and for the chosen variant) the gain is small: NSE 0.693 against 0.698, KGE 0.672 against 0.643, volume error 12.5 % against 14.6 %, error of the annual maximum -11.0 % against -16.7 %, share of years within 25 % 0.42 against 0.40. The variant is not adopted: the gains are within the block-to-block noise, and replacing v5 would need the whole chain to be recomputed.")
P("5.10 Peak correction and flood alerts", H2)
P("The tree model underestimates the largest flows. For each station, a tail ratio is computed from the development years (1999-2023) as the ratio of the observed to the model quantile, and each model value is multiplied by the ratio at its own probability:")
eq(r"r(p)=\frac{Q^{\mathrm{obs}}_p}{Q^{\mathrm{mod}}_p}\ \ (0.5\leq r\leq 4,\ r=1\ \mathrm{below}\ p=0.85),\qquad Q_{\mathrm{corr}}=Q_{\mathrm{mod}}\cdot r(p)",
   "p runs from 0.80 to 0.999. Details of the choice of the bounds and the results follow.")
P(  "With this correction, for the annual maximum, the median error falls from -19 % without correction to -9 % with the station ratio and -11 % with a ratio pooled over the other stations (leave-station-out); "
  "the share of years within 25 % rises from 0.51 to 0.63 (station) and 0.56 (pooled). The test period gives the same picture. The correction removes about half of the bias but not the scatter.")
fig("extremes_correction.png", "Error of the annual maximum without and with the tail correction: development (leave one year out) and test 2024-2026.", maxh=6 * cm)
table([["Flood level, test 2024-26 (calibrated model)", "Events", "Hit rate", "False alarms / alerts", "Median peak error, no correction", "With correction"],
       ["Level 2", 217, "0.57", "0.33", "-21 %", "-10 %"], ["Level 3", 38, "0.32", "0.40", "-28 %", "-17 %"], ["Level 4", 16, "0.06", "0.67", "-32 %", "-19 %"]], [4.6 * cm, 1.6 * cm, 1.8 * cm, 3 * cm, 3.4 * cm, 2.6 * cm])
P("The warnings do not change with the correction, because the alert thresholds are already scaled to the model's own median annual maximum (FOEN threshold times the ratio of model to observed maxima), which removes the same bias. "
  "The correction is therefore used to report the expected size of a peak (columns qp_* of the forecast file and the dashboard), and not to trigger warnings. "
  f"The alert level is a choice between hits and false alarms ({R('flood_alert_tradeoff')}). On the development years the F1 score is highest at the model threshold (k = 1.0) for levels 2 and 3 and flat for level 4. "
  "The forecast gives two levels: a <b>warning</b> when the control run reaches the model threshold, and a <b>watch</b> when any of the 21 members reaches 0.8 times the threshold. On the test years the lower threshold gives hit rates of 0.85, 0.71 and 0.31 "
  "at levels 2, 3 and 4 with 62 %, 68 % and 82 % of alerts false. Level 4 stays poor: only 16 events occurred in the test period, the tree model saturates beyond the range of its training data, and the hit rate over the development years is 0.41 at best. "
  "A classifier was also tested (LightGBM on rain of 1 to 14 days, model discharge, trend and season, trained on other stations): at the best development threshold it detects as many events as the threshold on the model (level 2, test: hit rate 0.64 against 0.66) but with 56 % false alarms against 36 %, and is worse at levels 3 and 4 (F1 0.16 and 0.09 against 0.41 and 0.10); it is not used. "
  "The member-based watch has no hindcast (no archive of past ensembles); its scores are those of the control run and will be replaced by scores of the archived runs when enough have accumulated.")
fig("flood_alert_tradeoff.png", "Hit rate and share of false alarms against the threshold factor k (calibrated model, development and test).", maxh=5.5 * cm)
story.append(PageBreak())

P("5.11 Lake regulation: documents read, limits used, and what is missing", H2)
P("On 24 December 2026 the regulation documents that could be downloaded were read in full (files in data/Level0/regulation/, limits in data/Level1/regulation/lake_limits_2026-12-24.csv, one row per limit with its source file and a status). "
  "Eleven documents are available: the BAFU fact sheets of June 2020 for Zürichsee, Thunersee, Brienzersee, the three Jura lakes, Lago Maggiore, Lago di Lugano and Vierwaldstättersee, the fact sheet of May 2020 for Zugersee, the 2014 fact sheet of Zürichsee, "
  "the Geneva regulation on the operation of the Seujet dam (RMORN, 17 September 1997, version of 4 September 2018) and the 1977 regulation of Zürichsee, which is a scanned chart and was read from the image. "
  "Each fact sheet also contains graphics that the text does not carry; they were read from the images: the <b>BAFU hazard stages 1 to 5 of the lake level</b> (the official flood warning levels of the lakes, read for ten lakes into data/Level1/regulation/lake_hazard_levels_2026-12-24.csv, accuracy 0.03 to 0.05 m), the seasonal regulation band of Lago Maggiore and the outflow capacity of Brienzersee (40 m3/s at 563.00 m, 225 m3/s at 565.00 m). The hazard stages are now in the forecast of the lakes (dashboard). "
  "A search of the web and of the BAFU pages found no further regulation texts: the BAFU page lists exactly these eight fact sheets, and the servers of the canton of Bern (AWA reports of 2010, 2012, 2014 and the Port brochure), Lucerne (SRL 764), Ticino, the Consorzio del Ticino and Geneva refuse automatic access (HTTP 403), so those documents could not be read. A few figures seen only in search results are listed in the table as reported and are not used. "
  "<b>The numerical limits in this report come from these documents only.</b> Two figures that came from news items and from a teaching site (a winter band of 405.60 to 405.80 m at Zürichsee and a maximum of 440 m<super>3</super>/s of the Aare at Bern) are marked as reported and not used.")
table([["Lake", "Document read", "Rule content available", "Missing"],
       ["Zürichsee", "Regulation 1977 (chart and 4 rules), fact sheets 2014 and 2020", "Regulation lines 30 to 230 m3/s by day and level, drawdown limit, threshold 406.15 m, steps of 5 or 10 m3/s, Limmat at most 600 m3/s", "Chart not digitized: the lines are not yet in the code"],
       ["Thunersee", "Fact sheet 2020", "Mean, low and flood levels; tunnel of 100 m3/s; outflow fixed for each day and level", "Regulierreglement 1998, exemption of 2006, flood rule of 2009"],
       ["Brienzersee", "Fact sheet 2020", "Mean winter and summer levels, low and flood limits, gate opens at 26 m3/s", "Regulation of the canton of Bern (AWA 2014)"],
       ["Bielersee, Neuchâtel, Murten", "Fact sheet 2020 (Jura lakes)", "Low and flood limits, mean levels, Murgenthal condition 850 m3/s, forecast regulation since 2008", "Regulierreglement 1980/82 (daily level-outflow diagram)"],
       ["Léman", "Geneva regulation 1997 (2018)", "Complete: monthly levels, 50 and 550 m3/s, leap-year lowering, anticipation", "Rules of the Seujet and Verbois operators, Emosson convention"],
       ["Lago Maggiore", "Fact sheet 2020", "Regulation band (Swiss datum), damage limit, principle of the rule", "Regulation of the Consorzio del Ticino, Swiss-Italian agreement"],
       ["Lago di Lugano", "Fact sheet 2020", "Damage limits, mean, extremes, purposes of the rule", "Linienreglement (diagram of outflow by level and day), treaty SR 0.721.325"],
       ["Vierwaldstättersee", "Fact sheet 2020", "Tolerance band 433.45 to 434.00 m, outflow proportional to level inside it, steps outside, 430 m3/s, 12 m3/s residual", "Wehrreglement (numerical relation inside the band)"],
       ["Zugersee", "Fact sheet 2020", "Seasonal target levels, gate rules (outflow 6.7 and 8.2 m3/s at 413.60 m)", "The internal regulation of the canton of Zug"],
       ["Walensee, Sempacher-, Hallwiler-, Baldegger-, Ägerisee, Sarnersee, Lac de Joux", "none", "none", "Walensee and Bodensee: not regulated according to the BAFU page. The others: not covered by the BAFU fact sheets; no document found"]], [3.0 * cm, 3.6 * cm, 5.4 * cm, 4.6 * cm], fs=7)
P("The record 2000-2026 was compared with the limits (figure below). The limits are soft: upper limits are exceeded in floods (Zürichsee 8 days above 406.60 m, Thunersee 26 days above 558.30 m, Lago Maggiore 31 days above 195.50 m), "
  "and lower limits in droughts (Zürichsee 61 days below 405.45 m; whether exceptions were granted on those days has not been checked against the cantonal notices). "
  "The Vierwaldstättersee stays inside its tolerance band on 74 % of the days and the Zugersee inside the spring and summer band on 37 %, which is expected because the band is a target that changes with the season. "
  "At the Léman the monthly level of article 2 is met within 10 cm on 55 % of the days (mean absolute deviation 0.11 m). The outflow of Zürichsee fell below 29 m<super>3</super>/s on 0.7 % of the days, consistent with the lowest regulation line of 30 m<super>3</super>/s. "
  "<b>The learned lake model of section 5.9 does not use these limits.</b> It learns from the record; the regulation texts serve to check it and are the basis for the next step, which is to replace the learned outflow by the rule where the rule is complete (Léman, Zürichsee after digitizing the chart).")
P("<b>Lake Geneva as a test of the rule.</b> The Geneva regulation (RMORN) is the only complete text: monthly target levels from 371.70 to 372.30 m, an outflow of 50 to 550 m<super>3</super>/s and anticipation of rises. "
  "It was written as an outflow rule that relaxes the level to the target of the month (one parameter, the time constant, fitted before the test years) and tested with the inflow of the following days known, as in section 5.9 (src/leman_rule.py). "
  "The result is negative for short leads: in 2024-2026 the level error at 5 days is 5.3 cm with the targets of the regulation, 4.8 cm with the targets of practice (monthly mean level), 5.0 cm for persistence and 4.6 cm for holding the last outflow, against 3.5 cm for the learned model. "
  "The fitted time constant is long (15 to 30 days): the monthly targets explain the seasonal course of the level but not the daily operation, which is also driven by the Seujet and Verbois power stations, the Arve and the weekly cycle. "
  "The regulation is therefore kept as a check and as a bound (50 to 550 m<super>3</super>/s) and the learned model remains the forecast.")
P("<b>Zürichsee.</b> The regulation of 1977 gives the outflow as a function of date and level (regulation lines of 30 to 230 m<super>3</super>/s). An automatic reading of the scanned chart failed (the vertices are too many and too close, and the grid is dense), so the lines are not coded. "
  "As a substitute, the same function (outflow by date and level, increasing with level) was fitted on the record before the test years (src/zurich_rule.py) and used as the regulation is used, with the level following from the water balance and the inflow of the coming days known. "
  "The outflow given the level of the day has an error of 21 to 27 m<super>3</super>/s, so the operation follows the regulation only roughly (pre-lowering, Sihl, forecasts). In 2024-2026 the level error at 5 days is 4.5 cm for this rule, 5.5 cm for persistence, 9.3 cm for holding the last outflow and 4.3 cm for the learned model. "
  "The rule is better than persistence from 3 days, but not better than the learned model at any lead. The fitted outflow was not compared numerically with the lines of the chart.")
fig("lake_limits_compliance.png", "Level of the lakes (5, 50 and 95 % by day of year, 2000-2026) and the limits of the regulation documents (red: low and upper limit; green: tolerance or target band).", maxh=8 * cm)

P("5.12 Inflows of the lakes: names, measurements and checks", H2)
P("The rivers that reach a lake were listed from the outlet points of the BAFU catchments (layer Gebietsauslass of the BAFU catchment data) lying within 60 m of the polygon of a lake of at least 1 km<super>2</super> (src/lake_inflows.py). "
  "Outlets between 60 m and 1 km from a lake are also kept when the catchment (at least 5 km<super>2</super>) does not contain the lake, because the BAFU river network stops before the lake for rivers that cross a town: La Morges (32 km<super>2</super>) ends 593 m from the polygon of Lake Geneva and was missed by the first version. This gives 946 outlets into 57 lakes; 858 remain after removing 88 duplicates (catchments nested in another inflow of the same lake, outlets of the same river with the same area, of which the one nearest to the lake is kept, and the Aare at Grimselsee counted twice). Two rivers that the distance rule took for inflows were removed after a check: the Sihl, which joins the Limmat below the outlet of Lake Zurich, and the Alp, whose entry into the Sihlsee is not confirmed. Three inflows of more than 30 km<super>2</super> were added by the wider rule: La Morges (Lake Geneva), Le Seyon (Lake Neuchatel) and the Verzasca (Lago di Vogorno). The river name comes from the BAFU table, or from the receiving river reach when the table has none; 403 of the 858 small catchments remain unnamed. "
  "A first version of this list, built from catchments nested in the lake catchment, was wrong for several lakes (for example it took a catchment of 5,239 km<super>2</super> as a tributary of Lake Geneva) and was replaced. "
  "An inflow counts as measured when a BAFU station lies on its catchment or on nested catchments covering at least 50 % of its area; 'partial' means 20 to 50 %. Water temperature is counted only for stations with a non-empty record. "
  "Of the 858 inflows, 812 have no discharge station and 832 no temperature station. Of the 156 larger than 10 km<super>2</super>, 110 have no discharge station and 130 no temperature station; all of them have a modeled discharge and temperature in the national run.")
P("The 86 inflows larger than 30 km<super>2</super> (31 lakes) were reviewed systematically (src/lake_inflows_review.py, one row each in data/Level2/lake_inflows/lake_inflows_review_2026-12-25.csv): stations with the same river name, stations nested in the catchment and the share of the area they cover (as a union, so that nested stations are not counted twice), "
  "modeled runoff (327 to 2,670 mm/yr, median 990: plausible everywhere), the lakes inside the catchment and other lakes at the outlet. Discharge is measured at 45 of the 86, partial at 3 (Canal de la Broye, Canal de la Thielle, L'Orbe) and absent at 38; temperature is measured at 26. "
  "For the 71 inflows of natural lakes the figures are 37 measured, 3 partial, 31 absent and 24 with temperature; the other 15 belong to reservoirs (Lago di Vogorno, Wohlensee, Klingnauer Stausee, Schiffenensee, Grimselsee, Lac de Gruyere, Sihlsee, Kloentaler See, Lai da Marmorera, Mauvoisin and the Rhone reservoir below Geneva), a classification made by hand from the lake names. "
  "The largest inflows without a station are La Jogne (179 km<super>2</super>), Canal Stockalper (92), Waegitaler Aa (90), L'Arnon (90), Dreiwaesserkanal (89), La Versoix (89) and the Jona (78). "
  "Two catchments (87 km<super>2</super> at Zuerichsee and 33 km<super>2</super> at Lago Maggiore) have no name in the BAFU table and two lake polygons have no usable name (one is the Alpnachersee); these were not guessed. "
  "The maps (eight figures, figures/lake_inflows_review_01 to 08.png, 31 lakes) were all looked at; this led to the correction of the panels of the Alpnachersee and of the Rhone reservoir, whose polygons have no usable name in the BAFU table, and of overlapping labels. The river code of the two unnamed catchments has no name on any reach in the BAFU data, so they were left unnamed; the Rhone reservoir below Geneva (Verbois or Chevres) is not confirmed. "
  "A station on an inflow does not mean that its record represents the whole inflow; the quality of the series was not examined here.")
fig("lake_inflows_review_01.png", "Inflows larger than 30 km2 of Lake Geneva, Bodensee, Lago Maggiore and Lake Neuchatel. Green: discharge and temperature measured; orange: discharge only; yellow: station on 20 to 50 % of the catchment; red: no measurement.", maxh=11 * cm)
_RV = pd.read_csv(ROOT / "data/Level2/lake_inflows/lake_inflows_review_2026-12-25.csv")
P("<b>Where discharge and temperature are predicted at an inflow without a station.</b> The national models give one series per BAFU catchment, valid at the <b>outlet of the catchment</b>, that is the downstream end of the reach, where the river leaves its basin (for an inflow, just above the lake). "
  "The coordinates of that point are in the table below (WGS84; the Swiss coordinates CH1903+/LV95 are in data/Level2/lake_inflows/lake_inflows_review_2026-12-25.csv). "
  "The same point is given for all 9,129 catchments of the national run in data/Level2/national/catchment_outlets_2026-12-25.csv (src/catchment_outlets.py); 98 catchments have no outlet point in the BAFU layer. "
  "Water temperature is predicted at the same point by the national version of model C, which has no discharge input. The values are the natural flow of model A and have no calibration, because there is no station.")
_rows = [["Lake", "Inflow", "Area (km2)", "Latitude N", "Longitude E", "Modeled mean flow (m3/s)", "T measured"]]
for _, r_ in _RV[_RV.q_status == "none"].sort_values(["lake", "area_km2"], ascending=[True, False]).iterrows():
    _rows.append([r_.lake, r_.river, f"{r_.area_km2:.0f}", f"{r_.lat:.4f}", f"{r_.lon:.4f}", f"{r_.model_q_mean_m3s:.2f}", "yes" if isinstance(r_.wt_station, str) else "no"])
table(_rows, [3.2 * cm, 3.4 * cm, 1.6 * cm, 2.0 * cm, 2.0 * cm, 2.6 * cm, 1.8 * cm])
P("Table: the inflows larger than 30 km<super>2</super> without a discharge station, with the point where the discharge and the temperature of the national models are given.", CAP)

P("5.13 Deficit of the lakes from the gauged inflows", H2)
_D = pd.read_csv(ROOT / "data/Level2/lake_inflows/lake_inflow_deficit_2026-12-25.csv")
P("To size a storage against drought, the model must not be the only source: the deficit of the model is wrong by a factor 0.4 to 1.7 depending on the year (section 6). The deficit was therefore computed from <b>measurements only</b> (src/lake_inflow_deficit.py). "
  "For each natural lake the inflows larger than 30 km<super>2</super> with a gauge on their own catchment are summed day by day (days when all are observed). The low-flow threshold is the Q347 of this sum over 2000-2026 (the flow exceeded 347 days a year), "
  "and the deficit of a hydrological year y (1 October to 30 September) is the volume that is missing below the threshold (equation below). The result is a lower bound of the inflow deficit: the inflows without a gauge are not in it, and the share of the inflow area that is gauged is given for each lake.")
eq(r"V_y=86400\sum_{t\in y}\max\left(0,\ Q_{347}-Q(t)\right),\qquad Q(t)=\sum_{i\ \mathrm{gauged}}Q_i(t)",
   "V_y is the deficit of the year y in m3 (shown in Mm3 below), Q_347 the flow exceeded 347 days a year by the sum Q(t) of the gauged inflows Q_i.")
_rows = [["Lake", "Gauged inflows / all", "Gauged area", "Q347 (m3/s)", "Median deficit (Mm3)", "Worst year (Mm3)"]]
for _, r_ in _D.dropna(subset=["deficit_max_Mm3"]).sort_values("deficit_max_Mm3", ascending=False).iterrows():
    _rows.append([r_.lake, f"{int(r_.n_gauged)} / {int(r_.n_inflows)}", f"{100 * r_.area_share:.0f} %", f"{r_.q347_m3s:.1f}", f"{r_.deficit_median_Mm3:.2f}", f"{r_.deficit_max_Mm3:.1f} ({int(r_.worst_year)})"])
table(_rows, [4.2 * cm, 2.8 * cm, 2.2 * cm, 2.4 * cm, 2.9 * cm, 2.5 * cm])
_none = ", ".join(_D[_D.n_gauged == 0].lake)
P("The worst year is 2006 for eight of the sixteen lakes, 2026 for the smaller lakes of the Plateau (Hallwil, Zug, Murten, Neuchatel) and 2025 for Lake Thun. Lake Geneva has a deficit in 96 % of the years, most lakes in half to two thirds. "
  f"No figure is possible from gauges for {_none}, which have no gauged inflow larger than 30 km<super>2</super>. <b>Limits.</b> Lake Neuchatel has gauges on four of eleven inflows (50 % of the area), so its figure is the least complete. "
  "The chains Bodensee Obersee and Untersee, and Neuchatel and Biel, are not independent (the lower lake receives the regulated outflow of the upper one), and their deficits must not be added. "
  "The deficits are volumes of inflow: they are not yet compared with evaporation, withdrawals or the residual flow required downstream, which is the comparison needed to size a storage (section 10).")
fig("lake_inflow_deficit.png", "Deficit of the gauged inflows below Q347 for the natural lakes (left; worst year and median year, logarithmic axis) and share of the inflow area larger than 30 km2 that is gauged (right).", maxh=11 * cm)

P("5.14 New stations of the Canton of Vaud", H2)
P("The hydrological watch of the Canton of Vaud (www.vhv.ch, DGE-DIRNA-EAU) publishes validated daily discharge and water temperature of stations that are not in the BAFU network. "
  "Access was approved for this sandbox on 25 December 2026. The 28 non-BAFU stations with an export were downloaded (src/download_vhv.py, data/Level0/vhv_vaud): 26 have discharge (479 station-years) and 17 have temperature, many from 1993 or 2007 to the end of 2025. "
  "The site marks its data as having no public standing and gives no licence, so the terms of reuse must be confirmed with the provider before any redistribution. "
  "<b>Matching to the BAFU catchments.</b> The station sheets (PDF, src/download_vhv_sheets.py) give the exact coordinates and the catchment area. A station is used only if a BAFU catchment of the national run contains it and has an area within 25 % of the sheet; "
  "catchments smaller than 5 km<super>2</super> are left out, as in the rest of the project, and one station is kept per catchment. Fourteen stations remain (ARB, ARN, AVV, BOI, BRS, BUR, CHA, CHB, EAS, FAV, GR5, MOR, NOC, TAL); "
  "the Grenet 6 station was removed by hand because only the catchment of another river had a similar area. The observed flow is rescaled by the area ratio so that the specific discharge is kept.")
P("<b>Test.</b> The stations were first used as a blind test of the existing models: median NSE 0.73 for discharge and RMSE 1.1 deg C for temperature at the reliably matched stations, the same level as at the BAFU test stations. "
  "They were then added to the training data of model A and of the national model C and the spatial test was repeated (src/vhv_retrain.py, vhv_retrain_wt.py). "
  "The Vaud stations were held out in seven random folds of two, so that every score is for a station never seen; the BAFU stations were always in the training set. "
  "This corresponds to an ungauged outlet in a region where gauged neighbours were added.")
table([["Median over the Vaud stations", "BAFU stations only", "With the other Vaud stations"],
       ["Discharge NSE (14 stations)", "0.74", "0.75 (better at 6 of 14)"],
       ["Discharge NSE of log flow (low flows)", "0.75", "0.80 (better at 11 of 14)"],
       ["Volume error (median of the absolute value)", "19 %", "19 %"],
       ["Temperature RMSE, deg C (13 stations)", "1.65", "1.49 (better at 9 of 13); in June to August 2.19 to 1.81"],
       ["Check on the 140 BAFU stations (NSE, spatial blocks)", "0.741", "0.739 (no loss)"]], [7 * cm, 3.6 * cm, 6.4 * cm])
fig("vhv_retrain.png", "Vaud stations held out in folds: discharge NSE, NSE of the log flow and temperature RMSE, model trained on BAFU stations only (horizontal axis) and with the other Vaud stations added (vertical axis).", maxh=7 * cm)
P("The gain is small and not uniform. The NSE of discharge hardly changes (0.74 to 0.75) and improves at only six of fourteen stations; the gain is clearer for low flows (NSE of the log flow 0.75 to 0.80) and for temperature (RMSE 1.65 to 1.49 deg C, and 0.4 deg C in summer). "
  "The two weakest cases do not improve: Chamberonne (CHB), whose flow is underestimated by about 40 % in both versions (its BAFU catchment is shared with other small streams of the Lausanne region, which may explain part of it), and Nozon (NOC), whose flow is overestimated by 45 % in both versions. "
  "Adding the stations does no harm elsewhere (median NSE of the 140 BAFU stations 0.741 against 0.739). With 14 stations out of 154 the effect cannot be large, but the stations lie in a region of the Plateau that had few gauges. "
  "The models retrained with the Vaud stations are saved as regional_v5_vhv.txt and river_temp_v3n_vhv.txt; <b>the national maps, the lake balance and the dashboard still use the previous models</b>.")
P("<b>National run with the retrained models</b> (data/Level2/national/q_sim_v6.npy and wt_v4n.npy, new files; the previous ones are kept). Over the 9,129 catchments the mean flow changes by -0.4 % at the median (5th to 95th percentile -10 % to +7 %), and by more than 10 % for 670 catchments, "
  "also far from Vaud (for example +19 % on the Lombach into Lake Thun and +14 % on the Aach at Arbon): a model that is refit with more data moves everywhere, and the held-out tests only cover the Vaud stations. "
  "In the Vaud and Fribourg region the median absolute change is 3.8 %. For the ungauged inflows to Lake Geneva larger than 30 km2 the changes are small (-0.5 % to +4 %) except the two Vaud streams that are now in the training set (La Morges -19 %, Le Boiron -12 %); these two are no longer a blind test. "
  "The weekly water balance of the ten lakes with a measured outflow is not improved (median NSE 0.92 before, 0.92 after; four lakes lose 0.01, none gains; Lake Geneva bias 1.6 % to 0.5 %). "
  "The summer temperature (July and August) changes by -1.9 to +1.4 deg C (5th to 95th percentile) and by more than 0.5 deg C on average over the year for 1,265 catchments, a larger and less certain change than the test gain of 0.16 deg C. "
  "<b>The dashboard was therefore not switched.</b> The retrained models are an option for the Vaud region; a national switch needs a decision (section 10).")

P("5.15 Drought volume: inflow deficit, evaporation, residual outflow and storage", H2)
_V = pd.read_csv(ROOT / "data/Level2/lake_inflows/lake_drought_volume_2026-12-25.csv")
P("Four terms are compared for the nine natural lakes that have both a measured outflow and gauged inflows (src/lake_drought_volume.py, years 2000 to 2026). "
  "(1) The <b>deficit of the gauged inflows</b> below their Q347 (section 5.13, hydrological year, lower bound). (2) The <b>evaporation</b> from the lake surface from May to November (Simstrat bulk formula, MeteoSwiss data). "
  "(3) The <b>reference residual outflow</b> Qmin, which is not a legal value: it is the Q347 of the observed outflow of the lake (30 m3/s for Lake Zurich, the value held into the Limmat). "
  "(4) The <b>storage needed</b> to hold Qmin from May to November, from the lake balance (largest rise of the cumulative deficit, section 7), and the stock between the level of 1 May and the low-water limit of the BAFU fact sheet, where one exists. "
  "<b>Withdrawals</b> (drinking water, irrigation, cooling) are not available as data and are not in any of the terms.")
_rows = [["Lake", "Qmin (m3/s)", "Evaporation May-Nov, median (Mm3)", "Storage needed, worst year (Mm3)", "Gauged inflow deficit, same year (Mm3)", "Stock above low-water limit (Mm3)"]]
for _, r_ in _V.iterrows():
    _rows.append([r_.lake, f"{r_.Qmin_m3s:.0f}", f"{r_.evap_median_Mm3:.0f}", f"{r_.need_worst_Mm3:.0f} ({int(r_.worst_year)})", f"{r_.inflow_deficit_worst_year_Mm3:.1f}", "-" if pd.isna(r_.stock_above_low_Mm3) else f"{r_.stock_above_low_Mm3:.0f}"])
table(_rows, [3.4 * cm, 1.8 * cm, 3 * cm, 3.2 * cm, 3.2 * cm, 2.8 * cm])
fig("lake_drought_volume.png", "Four terms of the drought volume in the year of the largest storage need of each lake (logarithmic axis above 1 Mm3).", maxh=8 * cm)
P("Three findings. <b>First</b>, evaporation is of the same order as, or larger than, the storage needed: 265 Mm3 on Lake Geneva from May to November against 12 Mm3 needed, 72 Mm3 against 61 Mm3 on Lake Zurich in 2026. Evaporation is already in the balance, so the storage is small only because the inflow compensates for it in most years. "
  "<b>Second</b>, the storage needed does not follow the measured inflow deficit. The correlation over the years is high only for the small lakes without a large regulated outflow (Zug 0.7, Lugano 0.8) and close to zero for the others (Zurich, Walen, Thun, Brienz, Biel): in a regulated lake the need depends on how much the outflow exceeds Qmin, that is on the operation, more than on the dry inflow. "
  "The inflow deficit of section 5.13 is therefore not a substitute for the balance, and the two must be read together. "
  "<b>Third</b>, in 2026 the storage needed on Lake Zurich (61 Mm3) exceeds the median stock above the low-water limit (44 Mm3) by 17 Mm3; Lake Biel in 2018 needs 64 Mm3 for a median stock of 32 Mm3, but its Qmin of 108 m3/s is a statistical value of the outflow, not a requirement, and the result must not be read as a shortage. "
  "The legal residual flows downstream of each lake, the withdrawals and the permitted level range are needed to turn these volumes into a storage target (section 10).")

P("5.16 Short checks", H2)
P("<b>Temperature plateau of La Morges.</b> The modeled summer maximum of La Morges stays at 19.95 to 19.97 deg C in 2025 and 2026. This is not a hard cap: the national model gives values up to 26.4 deg C elsewhere, and the top values at La Morges are all different. "
  "It is the usual shrinkage of a tree model towards the mean. In the spatial test the 99.9th percentile of the predictions is 25.0 deg C against 26.0 deg C observed, and in July and August the 95th percentile is too low by 1.2 to 1.3 deg C at the stations that are warmer than 18 deg C, and too high by 1 to 3 deg C at the cold ones. "
  "The measured annual maximum of La Morges was 19.3 to 23.0 deg C in 2008 to 2021, so the model is probably about 1 deg C low at the peak of a warm summer. No correction was made.")
P("<b>The two unnamed inflows.</b> Zurich (catchment 161932, 87 km2) and Maggiore (190316, 33 km2) have no river name in the BAFU data (codes CH0135660000 and CH0110240000) and their outlets touch the lake. "
  "From the coordinates, the first is at Schmerikon next to the Linth canal and the Aabach, and the second on the Gambarogno shore east of Locarno; they look like residual catchments of several small streams rather than one river, but this is an inference and was not confirmed. "
  "The name of the Rhone reservoir is still open.")
P("<b>Forecast skill by lead time.</b> The archive holds three ICON runs (23 to 25 December 2026) and the observations end on 24 December, so only two forecast days can be scored (src/forecast_skill_by_lead.py, 140 stations). "
  "The median absolute relative error of the control is 11 % on the first day and 21 % on the second. The band between the 10th and 90th percentiles of the ensemble contains the observation in only 3 % and 1 % of the cases, whereas 80 % is expected: "
  "on the first day the three values are identical (the member spread is zero), and the band is too narrow also on the second day. With two days from two runs this is an alert, not a result; the script must be rerun when the archive has several weeks, and the spread of the first days should then be examined.")

# ------------------------------------------------------------------ 6 validation
P("6. Validation, and how different systems are modeled", H1)
P("Real catchments are not natural. Glaciers store water for decades, karst springs follow rain in a few days or after months, hydropower moves water between seasons and between valleys, "
  "and lakes smooth and delay everything. The tree model A knows these systems only through descriptors (glacier share, karst share, turbine capacity and reservoir volume, lake share); it has no equation for any of them. "
  "The table shows how it performs for each type, on stations that were not used in training.")
rows = [["System (station group)", "n", "NSE regional", "NSE log regional", "Volume error", "NSE calibrated"]]
for r in VAL:
    rows.append([r["system"], r["n"], f'{float(r["nse_regional"]):.2f}', f'{float(r["nse_log_regional"]):.2f}', f'{float(r["vol_bias_abs_pct"]):.0f} %', f'{float(r["nse_calibrated"]):.2f}'])
table(rows, [6.4 * cm, 1 * cm, 2.3 * cm, 2.5 * cm, 2.2 * cm, 2.5 * cm])
P("Groups overlap (a catchment can have glaciers and hydropower). 'Volume error' is the median absolute error of the mean flow. The list is the project's own classification: ice above 5 % of the area, karst above 25 %, "
  "turbine capacity of at least the mean flow, lakes above 5 % of the area.", SM)
P("How each system is modeled", H2)
table([
    ["System", "Treatment in A to E", "Validation result", "Main weakness"],
    ["Glaciers", "Ice melt by degree-days on the SGI2016 area in nine bands; glacier share and mean altitude as descriptors. Glacier area is fixed in time.", "NSE 0.70 regional, 0.85 calibrated. Highest volume error among the groups after karst (15 %). In G: balance within 0.3 m w.e. per year of GLAMOS after the declared term.", "Melt is a degree-day approximation; no dynamics of ice; shrinking area in 2003-2026 not represented."],
    ["Karst", "Karst share as a descriptor only; memory from 90-day antecedent sums.", "Lowest regional NSE (0.64) and the largest volume error (24 %); calibration restores 0.80.", "Underground catchments differ from surface catchments; the volume of a spring is not known to the model."],
    ["Hydropower", "Turbine capacity and reservoir volume as descriptors; calendar flags for weekday operation. G has a reservoir that stores summer runoff and releases it in winter. Stations whose flow is strongly regulated are outside domain C.", "NSE 0.70 regional, 0.79 calibrated, but NSE of the logarithm only 0.57 regional: low flows are the weak point. 33 strongly regulated or diverted stations excluded.", "Operation is not predicted from prices or demand; diversions to other basins not represented."],
    ["Lakes", "Water balance (D) with a measured level and outflow; the discharge of a station below a lake comes from A plus the lake effect through the balance (or the measured outflow).", "Stations with lakes upstream: NSE 0.76 regional, 0.83 calibrated, the best group. Lake inflow NSE 0.92 (weekly).", "Evaporation uncertain by 30 %; outflow rules from record and fact sheets, not from full regulations."],
    ["Snow", "Nine altitude bands, lapse 6.5 K/km, rain-snow transition 0 to 2 deg C, degree-day melt.", "Tree model input correlates 0.4 with CAMELS-CH snow water equivalent; hybrid 0.97 to 0.99.", "Snow is not an input that is checked in A; the model learns to compensate."],
    ["Regulated or diverted rivers", "Excluded from domain C. The national model gives the natural flow, not the observed one.", "For 27 of the 33, mean flow within 20 % in only 26 % of cases; ratio median 1.05; 44 % above 1.5.", "A flood or low-flow estimate at these stations is the natural one; do not read it as the observed one."],
], [2.2 * cm, 5 * cm, 5.2 * cm, 4.6 * cm])
P("Uncertainty", H3)
P("A random forest trained to predict the model error from the spatial folds has a rank correlation of 0.39 with the true error for discharge and 0.15 for temperature. The dashboard therefore shows an uncertainty class for discharge only as a hint, and not for temperature.")
P("Tests of the software", H3)
P("The pipeline has ten automated tests (<font face='Courier'>src/tests/test_pipeline.py</font>) on station reading, ordering of thresholds, evaporation bounds, the lake balance identity, the inflow skill floor, physical national discharge, unbiased gauged catchments, river temperature, consistency of the storage tables and the protection of Level0; all pass. A browser-free test of the dashboard code (jsdom) runs the page and the four events with no error.")
story.append(PageBreak())

P("Dry years: overestimate of low flows by the regional model", H2)
P("In July to November 2026 the regional model (A) overestimates the discharge of the held-out stations by 14 % (median of 139 stations; NSE 0.40, against 0.70 in 2024-2026 as a whole), and 62 stations have a volume error above 30 %. The local calibration (B) is better (median bias +9 %, NSE 0.68). "
  "The autumn of 2026 was very dry (discharge from August to November at 55 % of the 1999-2025 mean for the median station), but dryness alone does not explain the error: the dry years 2003, 2018 and 2022 give biases of +4, -0.3 and +6 %. "
  "Three tests were run (src/drought_bias_test.py, src/drought_memory_test.py; data/Level2/q_v6/). (1) The headline cross-validation keeps every year in training, so a dry year is known from the neighboring stations; leaving the test year out of training changes the July-November bias by less than 2 points (2003: 4.2 to 3.8 %, 2018: -2.1 to 0.6 %, 2022: 5.7 to 7.6 %). This is not the cause. "
  "(2) The days below the station's own 25th percentile of the observed discharge are overestimated by 20 to 35 % in every year, including the normal year 2012, but this figure is inflated by the selection: a day is 'low' because the measurement is low, so the errors of the model on these days are mostly positive. Choosing the low days from the prediction, as one must at a site without a gauge, the bias is +5, 0, -3, +4, +10 and +13 % in 2003, 2011, 2015, 2018, 2022 and 2026 (src/lowflow_correction.py); in 2026, 62 % of the days were in the observed low class (25 % in a normal record). "
  "(3) The observed runoff ratio of July-November 2026 (0.38) is the lowest of all years (0.46 in 2003, 0.47 in 2018, 0.57 in 2012) although the rain (488 mm) was not the lowest; it was the warmest July-November (11.1 C against 10.4 C in 2018) after a dry January-June (480 mm, among the lowest), and the model predicted a ratio of 0.42. "
  "Adding the 180- and 365-day windows of water input and evapotranspiration reduces the 2026 bias from +10 to +4 % (test protocol), and the bias on low-flow days in the three dry years by 6 to 13 points, with a gain of 0.03 to 0.05 in NSE in these years. "
  "The effect is nil when all days and years are pooled (development protocol, NSE 0.738 against 0.734; dry years alone 0.689 against 0.696) and slightly negative in normal years (NSE of log flow 0.72 against 0.69 in 2012). The extra windows were therefore not adopted in the production model; the local calibration is the recommended low-flow estimate. "
  "The hybrid model has a smaller bias in 2026 (+9 %) but a lower NSE (0.35), so the physics does not remove the problem. A cause outside the model (rain undercatch in a dry year, withdrawals, soil and groundwater deficit) cannot be excluded.")

P("Can the local calibration be trusted in a dry year it has not seen?", H2)
P("The calibration (model B) was fitted on the discharge of each station up to 31 December of the year before the test year and applied to that year (src/calibration_drought_validation.py, 139 to 140 stations, July to November; dry years 2003, 2011, 2015, 2018, 2022 and 2026, normal years 2012, 2017, 2021, 2024 and 2025). "
  "<b>Dynamics: yes.</b> The calibrated model is better than the regional model in all eleven years: in the six dry years the median NSE is 0.60 to 0.72 against 0.38 to 0.57, and the NSE of log discharge 0.64 to 0.81 against 0.38 to 0.60; the day-of-year climatology of the calibration years is far worse (negative NSE). "
  "<b>Size of a drought: no.</b> The deficit is still wrong. (The bias on the days below the 25th percentile of the observed flow remains +9 to +30 %, but this measure is inflated by the selection on the measurement, as explained above; the deficit below is not.) "
  "As a result the water deficit below the low-flow threshold Q347 (the quantity that sizes a drought storage, summed over the stations that have a deficit) is underestimated: the calibrated model gives 0.19 of the observed deficit in 2003, 0.34 in 2022, 0.42 in 2026, 0.54 in 2018, 0.90 in 2011 and 0.97 in 2015 (the regional model gives 0.53 to 1.29). "
  "The relative error of the annual 7-day minimum is +3 to +18 % in the dry years. Adding a low-flow term to the calibration does not change this (ratios within 0.05). In the normal years the ratio varies from 0.37 (2025) to 3.1 (2024, when the level is biased low by 11 %), so it is not a stable correction either. "
  "For the design of a drought storage the observed low-flow statistics must therefore be used at the gauged sites. The test covers the stations with discharge records only, and the station-year samples are not independent (the weather is shared).")
fig("calibration_temporal.png", "Temporal validation of the local calibration, July to November (median of the stations): bias on low-flow days, NSE of log discharge, and water deficit below Q347 as a share of the observed deficit. * dry year.", maxh=7 * cm)
P("<b>No correction factor for ungauged sites.</b> A correction of the low flows of the regional model was looked for from the catchment descriptors (area, altitude, slope, rain, land use, glacier share, hydropower, karst and rock fractions; src/lowflow_correction.py). The log of the ratio of observed to predicted discharge on the days of low predicted flow has a median of 0.02 (factor 1.02) and a standard deviation of 0.39 among the 140 stations. "
  "A ridge regression and a random forest, fitted on the stations outside a spatial block and applied to the block, predict it with an error of 0.42 and 0.43, no better than a constant (0.39): the descriptors carry no information on it, and multiplying the low flows by the predicted factors changes the deficit ratios by less than 0.07. "
  "At a site without a gauge, with the low-flow threshold also taken from the model, the deficit below Q347 of the regional model is 0.40, 1.36, 1.73, 0.76, 0.59 and 0.46 of the observed deficit in 2003, 2011, 2015, 2018, 2022 and 2026. The error therefore depends on the year (a factor 0.4 to 1.7) rather than on the site, and cannot be removed with a factor: the modeled deficit of an ungauged site has to be quoted as a range, here a factor of about 2.5 up or down.")
fig("lowflow_correction.png", "Correction of the low flows of the regional model from catchment descriptors (stations of a spatial block left out): bias on the days of low predicted flow, deficit below Q347 as a share of the observed deficit, and factor predicted against observed.", maxh=7 * cm)

# ------------------------------------------------------------------ 7 events
P("7. Illustrative events: floods and droughts with proposed mitigation", H1)
P("The four events are replayed with the mitigation module of the dashboard (model E on model D). Each shows the observed series (black), the series with the proposed manoeuvre (blue), the outflow of the lakes used as levers, "
  "and the station of the system that changes the most. The grey band marks the period of the manoeuvre. The proposal is the one found by the optimizer under the rules of the BAFU fact sheets, with hindsight. "
  "A real manager would not know the event 7 to 21 days ahead with this certainty; the lead times below are the time between the start of the manoeuvre and the peak or the minimum.", B)


def ev_block(key, title, context, reading, mit):
    e = EV[key]; o = e["opt"]
    story.append(Paragraph(title, H2))
    P(context)
    d = ", ".join(f"{next(l['name'] for l in e['lakes'] if l['id'] == k)} {v:+d} m3/s" for k, v in o["d"].items() if v)
    vb, va = o["vBefore"], o["vAfter"]
    P(f"<b>Proposal of the optimizer.</b> {d}; start {o['st']} days before the date of the event, duration {o['du']} days, lead time {o['lead']} days. "
      f"Volume beyond the alert thresholds: {vb['hm3']:.1f} to {va['hm3']:.1f} hm3 (millions of m3); lake level beyond limits: {vb['mday']:.1f} to {va['mday']:.1f} m days.")
    P(reading); P("<b>Mitigation and limits.</b> " + mit)


ev_block("luzern_flood_2021", "7.1 Flood of Lake Lucerne, July 2021",
         "Heavy rain around 13-17 July 2021 brought Lake Lucerne to 434.92 m on 17 July, 67 cm above the alert threshold of degree 3 (434.25 m) and above that of degree 5 (434.75 m), and the Sarneraa to 54 m3/s, above its degree-3 threshold of 45 m3/s. "
         "The only lever lakes in the system are Lake Sarnen and Lake Lucerne itself, whose outflow was already large.",
         "The dashboard computes a storage deficit of 41.6 million m3 for the event (54 needed, 12.5 feasible, 47 cm above the limit). The best action found is to lower the Sarnersee outflow by 10 m3/s, which reduces the volume above the thresholds from 69.7 to 68.3 hm3, 2 %.",
         "No admissible action changes the outcome: the volume beyond the threshold is of the order of the whole event, and the lever lakes cannot hold it. "
         "This case is shown because it is honest about the limit of the tool: a flood this size is met by forecasts and flood protection works (retention basins, flood walls), and not by the lake regulation alone. "
         "Pre-releasing before the event needs a forecast of several days, which the project does not have yet.")
fig("report_events_flood.png", "Two floods. Top: Lake Lucerne, July 2021 (almost no effect of any admissible action). Bottom: Jura lakes and Lake Biel, August 2005 (the Aare at Brugg is raised by the earlier release, to about 1,040 m3/s, below its threshold of 1,100). Left: level of the lake; centre: outflow of the lever lakes, observed (dotted) and proposed (solid); right: the station that changes most.", maxh=12.5 * cm)
ev_block("biel_flood_2005", "7.2 Flood of the Jura lakes and Lake Biel, August 2005",
         "On 21-23 August 2005 the Aare basin received extreme rain. The level of Lake Biel reached 430.56 m, 51 cm above the threshold of degree 3 (430.05 m), and the Aare at Hagneck 1,020 m3/s, above its threshold of 1,000 m3/s. "
         "Brienz, Thun and Biel are in series, and the Aare below Biel is the bottleneck for the lower Aare.",
         "The replay lowers the outflow of Lake Brienz by 60 m3/s, of Lake Thun by 120 m3/s and increases the outflow of Biel by 190 m3/s, from 7 days before the peak for 7 days. "
         "The volume above the thresholds decreases from 118.6 to 74.4 hm3 (-37 %), the lake level beyond limits from 9.2 to 6.7 m days. The peak of Lake Biel falls to 430.37 m, still above the threshold.",
         "The manoeuvre stores water in Brienz and Thun (they have the most room, since they are the upper lakes) and releases it from Biel before the peak arrives. It needs a lead time of about a week, and it works only because the forecast is assumed perfect. "
         "Heavy rain in the Aare basin can be forecast several days ahead, so this is the type of event that a forecast chain would help. The price is a higher flow downstream before the peak: at Brugg the replay reaches about 1,040 m3/s instead of the observed 896 m3/s, still below the degree-3 threshold of 1,100 m3/s. The release stays inside the limits of the fact sheets in the replay.")
fig("report_events_drought.png", "Two low-water events. Top: Lake Biel and the Aare, autumn 2018. Bottom: Lake Zurich and the Limmat, summer 2026. The dashed line is the Q347 low-flow reference of the station or the lowest lake level for an extra release.", maxh=12.5 * cm)
ev_block("biel_drought_2018", "7.3 Low water of Lake Biel and the Aare, autumn 2018",
         "The summer of 2018 was one of the driest on record. In November, the Aare at Thun fell to 29 m3/s, below its Q347 reference (36 m3/s), and the level of Lake Biel reached 428.82 m.",
         "The optimizer proposes to release 40 m3/s more from Lake Brienz and 90 m3/s more from Lake Thun for 14 days, with a small increase (10 m3/s) at Biel, starting 14 days before the minimum. "
         "The volume below the low-water thresholds at the stations of the system decreases from 286.2 to 193.5 hm3 (-32 %).",
         "The water comes from the upper lakes, so their levels fall: the level shortfall of the lakes beyond limits grows from 0 to 4.5 m days. This is the trade of every drought manoeuvre: the water of the river is paid for by the lakes. "
         "Whether it is acceptable depends on navigation, shores, ecology and the water needed later; the tool shows the cost, and the decision is not a technical one. "
         "The Q347 is a statistical low-flow reference, not a legal residual flow; residual flows by site (BAFU law, Art. 31 GSchG) are not in the replay.")
ev_block("zurich_drought_2026", "7.4 Low water of Lake Zurich and the Limmat, summer 2026",
         "In summer 2026 Lake Zurich fell steadily from 405.94 m in July. The lowest level for an extra release (405.45 m, minimum outflow 30 m3/s held into the Limmat) was reached in September and the level fell to 405.23 m on 7 October. The Aare at Untersiggenthal stayed below its Q347 (268 m3/s) for part of the summer.",
         "The optimizer proposes an extra release of 60 m3/s from Lake Zurich for 21 days from mid-July, to support the Limmat and the Aare below. The volume below the low-water thresholds falls from 565.3 to 541.6 hm3 (-4 %), "
         "while the lake reaches the limit of 405.45 m about three weeks earlier (mid-August instead of September), 6.2 m days below the limit.",
         "This is an example of a manoeuvre that gives little and costs much: the lake is lowered below its own limit to keep the Aare at Untersiggenthal slightly higher during a few days. A drought of this size comes from the whole basin, and Lake Zurich is a small part of the water that the Aare needs. "
         "Other levers (Walensee is not regulated; Murten and Neuchatel are not levers in this system) do not exist. The tool recommends to do little.")
P("Summary of the four events", H3)
table([["Event", "Action", "Effect", "Cost", "Reading"],
       ["Lucerne flood 2021", "Sarnersee -10 m3/s", "69.7 to 68.3 hm3 (-2 %)", "none", "no admissible action helps"],
       ["Biel flood 2005", "Brienz -60, Thun -120, Biel +190 m3/s, 7 days", "118.6 to 74.4 hm3 (-37 %)", "lakes fuller before peak", "forecast of about a week needed"],
       ["Biel low water 2018", "Brienz +40, Thun +90, Biel +10, 14 days", "286.2 to 193.5 hm3 (-32 %)", "4.5 m days of lake level", "water taken from the upper lakes"],
       ["Zurich low water 2026", "Zurich +60 m3/s, 21 days", "565.3 to 541.6 hm3 (-4 %)", "6.2 m days of lake level", "little gain, high cost"]], [3.4 * cm, 4.8 * cm, 3.4 * cm, 2.8 * cm, 2.6 * cm])
story.append(PageBreak())

# ------------------------------------------------------------------ 8 no lakes
P("8. The case without lakes", H1)
P("The lakes dampen floods, raise low flows and warm the rivers below. A way to see what the lakes do is to ask how the rivers would look without them. Three estimates were made.")
P("8.1 Statistical estimate, six stations (<font face='Courier'>no_lakes.py</font>)", H2)
P("The flow of a station below lakes is reconstructed without the lakes by adding the lake storage change (A dh/dt) to the observed flow, 1999-2025 (27 years).")
table([["Station", "Lakes upstream", "Annual flood (m3/s) with / without", "Change", "7-day low flow with / without", "Change"],
       ["Aare, Bern", "Thun, Brienz", "377 / 484", "+28 %", "40.5 / 36.6", "-10 %"],
       ["Aare, Murgenthal", "Biel, Thun, Brienz", "690 / 1,028", "+49 %", "123.7 / 101.9", "-18 %"],
       ["Reuss, Mellingen", "Vierwaldstatter, Zug, Sarnen, Aegeri", "459 / 642", "+40 %", "48.3 / 39.5", "-18 %"],
       ["Limmat, Baden", "Zurich, Walen", "330 / 452", "+37 %", "42.5 / 33.7", "-21 %"],
       ["Rhone, Chancy", "Geneva", "797 / 1,058", "+33 %", "122.9 / 112.8", "-8 %"],
       ["Tresa, Ponte Tresa", "Lugano", "110 / 158", "+44 %", "4.9 / 3.6", "-27 %"]], [3.2 * cm, 4 * cm, 3.4 * cm, 1.6 * cm, 3.4 * cm, 1.6 * cm])
P(f"{R('no_lakes_discharge')} shows the observed and the reconstructed series in the flood of August 2005 and in the drought of 2018: without lakes the 2005 peaks are 1.3 to 1.8 times higher at five of the six stations and the low-flow days of 2018 lower and more variable.")
fig("no_lakes_discharge.png", "Observed discharge (blue) and discharge reconstructed without the lakes (orange) at six stations: flood of August 2005 (left) and drought of 2018 (right).", maxh=13 * cm)
P(f"{R('no_lakes_extremes')} summarizes the annual flood and the seven-day low flow.")
fig("no_lakes_extremes.png", "Annual flood and seven-day low flow with and without lakes at the six stations.", maxh=5.5 * cm)
P("8.2 Temperature (indicative)", H2)
P("With the lakes removed from the predictors of the temperature model, the median river temperature of the reaches below lakes is lower by 3.6 deg C in June to August and by 0.6 deg C in December to February. "
  "The model has no heat budget, so these numbers are statistical shifts. They show that the lakes make the rivers below them warmer in summer and slightly colder in winter, and no more than that. "
  f"{R('no_lakes_temperature_map')} maps the change by river reach: the effect is largest immediately below the lakes (the darkest reaches, about 4 to 5 deg C, are on the Rhine in the north-east and on the Rhone near Geneva in summer 2025) and decreases downstream.")
fig("no_lakes_temperature_map.png", "Change of modeled river temperature when the upstream lakes are removed, for reaches below a lake (grey: no upstream lake). Left: summer 2025. Right: winter 2024/25.", maxh=7 * cm)
P("8.3 Hybrid model on the Aare to Thun", H2)
P("The same question was asked of the hybrid model (2000-2025), by removing the lake rules. Against a reconstruction made from observations and the model A storage change, floods are higher by 17 % (Ringgenberg) and 19 % (Thun) without the lakes, "
  "and low flows are lower by 15 % and 11 %. The hybrid, with and without lakes, gives floods +19 % and +22 % but low flows -1 % and -3 %: the flood effect is reproduced, the low-flow effect is not, "
  "because the low-flow bias of the hybrid is larger than the lake effect. NSE against the reconstruction is 0.75 and 0.85 for the hybrid, 0.79 and 0.86 for the tree model A. "
  "The 2025 record at Ringgenberg has an implausible 0 m3/s in the seven-day minimum, left in.")
fig("hybrid_no_lakes.png", "The Aare to Thun without lakes: hybrid model, reconstruction from observations and tree model A.", maxh=8 * cm)
P("8.4 What it means", H2)
P("Three results are robust: floods would be 17 to 49 % higher below the lakes, low flows 8 to 27 % lower, and the effect grows with the share of the basin that drains through lakes. "
  "The size of the effect on low flows depends on the method and is the least certain. The lakes are, in effect, the main water store of the Swiss lowlands; any additional storage that is considered for drought should be compared with this. "
  "The estimates assume that the climate and the land use stay as they are.")
story.append(PageBreak())

# ------------------------------------------------------------------ 9 dashboard
P("9. How to use the dashboard", H1)
P("The dashboard is a web page (an artifact, private to the project) with a French and an English interface (FR/EN switch at the top right). It reads data prepared by the pipeline. "
  f"It has two views: the map and the page of a site. {R('report_dash_map')} shows the map view in English on the last day of data.")
fig("report_dash_map.png", "The map view on 19 December 2026 (snapshot of the dashboard): date field and week strip, color code and site filters, map of the 189 sites and the rivers, the list of sites to watch, and the legend.", width=W * 0.97)
P("9.1 The map", H2)
bullets([
    "<b>Day</b>: choose any day from 1 January 1999 to the last day of data. The strip <b>This week</b> shows the alert state of the seven days that end on the chosen day (each button carries a small bar with the share of sites in alert).",
    "<b>Color code</b>: <i>State of the day</i> (alert level from the thresholds of BAFU: levels 2 to 5 for flood, three classes of low water); <i>Model uncertainty</i> (expected error class of the discharge model at the station); <i>Water temperature</i> (stations); "
    "<i>All rivers: temperature</i>, <i>All rivers: discharge</i> and <i>All rivers: discharge uncertainty</i> (every reach, from models C and A).",
    "<b>Sites</b>: all, lakes only, rivers only. A click on a lake, a station or a river reach opens its page. Squares and areas are lakes; triangles up are floods and down are low water.",
    "<b>To watch today</b>: the list of the sites above a threshold on the chosen day, most severe first. On 19 December 2026 there is no flood alert and 18 sites are in low water, among them Lake Hallwil and the Rhine at Diepoldsau.",
])
P("9.2 The page of a site", H2)
P("The page of a station or a lake has the following parts (labels as in the English interface where they appear in the snapshots):")
bullets([
    "The series of the last days with the climatological band (10th to 90th percentile of 1999-2025) and the thresholds, with the observed value and the model.",
    "The alert thresholds (minimum and maximum) and the quality of the model at the station (training and test scores).",
    f"<b>Calibration: observation and model over the whole period</b> ({R('report_dash_calibration')}): weekly means of the measurement (blue), of the regional model of natural flow (orange) and of the model calibrated on the station (green).",
    "<b>The ten largest floods or ten most severe droughts</b> of the site, with a table and a chart of the selected event.",
    f"<b>Water temperature: measurement and validation of the model</b> ({R('report_dash_temperature')}): model against measurement at stations not seen in training, typical error by month, and the weekly series of measurement, model and calibrated model.",
    "<b>Mitigation</b>: act on the lakes and see the effect upstream and downstream (next paragraph).",
    "The legal and regulation basis of the lake or river; an informative summary, not validated by a lawyer.",
])
fig("report_dash_calibration.png", "Calibration panel of a river station: weekly means of the measurement (blue), the regional model of natural flow (orange) and the model calibrated on the station (green), 1999-2026 (snapshot of the dashboard).", width=W)
fig("report_dash_temperature.png", "Water temperature panel of a river station: model against measurement at unseen stations, typical error by month (bars: RMSE; dots: absolute bias) and weekly series (snapshot of the dashboard).", width=W)
P("The snapshots above were taken before the quantile-quantile plot of daily discharge (log scale, regional and calibrated model against measurement) appeared under the calibration chart. "
  f"The panel was in the page code but was not drawn in the browser; it is now drawn for the 140 stations of domain C (page version 21). The same comparison is shown in {R('report_river_calval')}. The fix was tested without a browser only, and should be confirmed on the live page.", SM)
P("9.3 The mitigation module", H2)
P("For the selected event, the module has a manual mode (set a change of outflow in m3/s for each lever lake, with a start and a duration) and an automatic mode (the optimizer of model E). "
  "It shows the lake level and the outflow with and without the manoeuvre, and the volume beyond the alert thresholds before and after. The levers and the limits are those of the BAFU fact sheets. "
  "An action that exceeds the capacity of the outlet or a limit is cut and the cut is shown. The four events of section 7 are the 'Lucerne, 2021', 'Biel, 2005', 'Biel, 2018' and 'Zurich, 2026' entries of the lists of events.")
P("9.4 Reading the colors with care", H2)
bullets([
    "A site colored by the model, with no gauge, is an estimate of natural flow. At a strongly regulated station the observed flow can be very different.",
    "Temperature has no uncertainty class: the model does not tell where it is wrong.",
    "The quality card gives the NSE per station; below 0.5 the model should not be used to decide anything at this station.",
    "The daily value of the last days uses the preliminary rain product (RprelimD), which is revised weeks later.",
])
P("9.5 Updating", H2)
P("The pipeline in <font face='Courier'>src/</font> reads the BAFU API and the MeteoSwiss open data, rebuilds the features, runs models A to D and writes the data files of the dashboard. A daily update is not automated yet. "
  "The workflow is shown on pages 1 to 5 of <font face='Courier'>documents/2026-12-21_workflow_overview_en.pdf</font>.")
story.append(PageBreak())

# ------------------------------------------------------------------ 10 next steps
P("10. Next steps", H1)
table([["Step", "Why", "Effort"],
       ["Tributary information for every lake: name the two unnamed inflows (Zuerichsee 87 km2, Lago Maggiore 33 km2), confirm the Rhone reservoir, and add gauges or temperature series on the 38 inflows larger than 30 km2 without discharge", "First step of the ALPWATERS aim (section 1); the list is in data/Level2/lake_inflows/", "medium: another source of names; gauges need the cantons"],
       ["Compare the lake deficits of section 5.13 with evaporation, withdrawals and the residual flow required downstream", "Gives the volume to store against drought (goal 2)", "medium"],
       ["Test the band temperature from ICON against the lapse rate (review comment, section 2)", "Removes the fixed gradient of 6.5 K per km where it fails", "low, once weeks of ICON are archived"],
       ["Run the daily job for several weeks and score the forecasts by lead time against persistence", "The forecast runs but is unscored; this decides whether the 7 to 21 day manoeuvres are usable", "low: schedule src/run_daily.py; scoring script to write"],
       ["Regulation rules from cantons and operators (Lucerne, Zurich, Geneva, Neuchatel, Thun)", "Replaces the slope dQ/dh and the fact-sheet limits by the real rules; makes mitigation realistic", "medium: needs documents and contacts"],
              ["Heat budget for water temperature, hybrid", "Needed for scenarios of temperature, such as the case without lakes", "high"],
       ["Test air2stream with parameters regionalized from descriptors, same spatial blocks as model C", "A physically based temperature model for places without data; on hold since the question of use at ungauged sites", "medium"],
       ["Blend of the hybrid and the tree model, fixed on development data", "May combine the accuracy of the tree and the consistency of the hybrid; not yet run", "low"],
       ["Joint discharge and temperature model", "Temperature depends on discharge, which is modeled separately", "medium"],
       ["Full uncertainty (disagreement between two model families)", "The present uncertainty has weak skill", "medium"],
       ["Complete data for December 2026; second look at precipitation undercatch in snow", "Last month of the series; bias of the grid in the Alps", "low"],
       ["Pollution propagation prototype (travel times already in model E)", "Same network, other use", "low"],
       ["A second review of this report, by a hydrologist", "Review 1 (project lead, 25 December 2026) is in the revision log; no hydrologist has reviewed the interpretation", "low"]], [6.5 * cm, 7.2 * cm, 3.3 * cm])
P("Priority", H2)
P("The first two lines decide whether the tool is operational. Without scored forecasts, the four events are demonstrations; without the real rules, the proposals are indications. The other steps improve confidence but do not change what the tool is for.")

# ------------------------------------------------------------------ 11 references
P("11. References and files", H1)
P("Status: <b>[checked]</b> = title, authors, journal, year and DOI seen in the search result of the publisher or an index; the full text was not read, with a few exceptions noted. "
  "<b>[not checked]</b> = cited from memory of the AI, no source was opened in this project; verify before use.", SM)
refs = [
    ("Feigl, M., Lebiedzinski, K., Herrnegger, M., Schulz, K. (2021). Machine-learning methods for stream water temperature prediction. Hydrology and Earth System Sciences 25, 2951-2977. doi:10.5194/hess-25-2951-2021.", "checked"),
    ("Frame, J. M., et al. (2022). Deep learning rainfall-runoff predictions of extreme events. Hydrology and Earth System Sciences 26, 3377-3392. doi:10.5194/hess-26-3377-2022.", "checked"),
    ("Gaudard, A., et al. (2019). Simstrat v2.1: a one-dimensional lake model for lakes and reservoirs. Geoscientific Model Development 12, 3955-3974. doi:10.5194/gmd-12-3955-2019.", "checked"),
    ("GLAMOS (2026). Glacier mass balance, fixed-date series. doi:10.18750/massbalance.2026.r2026; GLAMOS (2024) Glacier volume change, doi:10.18750/volumechange.2025.r2025.", "checked (DOI given by the data provider)"),
    ("Gupta, H. V., Kling, H., Yilmaz, K. K., Martinez, G. F. (2009). Decomposition of the mean squared error and NSE performance criteria. Journal of Hydrology 377, 80-91. doi:10.1016/j.jhydrol.2009.08.003.", "checked"),
    ("Hochreiter, S., Schmidhuber, J. (1997). Long short-term memory. Neural Computation 9, 1735-1780.", "not checked"),
    ("Hock, R. (2003). Temperature index melt modelling in mountain areas. Journal of Hydrology 282, 104-115. doi:10.1016/S0022-1694(03)00257-9.", "checked"),
    ("Hoge, M., et al. (2023). CAMELS-CH: hydro-meteorological time series and landscape attributes for 331 catchments in hydrologic Switzerland. Earth System Science Data 15, 5755-5783. (Data set DOI on Zenodo is ambiguous between versions; the project used the version 0.9 record 15025258.)", "checked"),
    ("Ke, G., et al. (2017). LightGBM: a highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems 30, 3146-3154.", "checked"),
    ("Knoben, W. J. M., Freer, J. E., Woods, R. A. (2019). Inherent benchmark or not? Comparing Nash-Sutcliffe and Kling-Gupta efficiency scores. Hydrology and Earth System Sciences 23, 4323-4331. doi:10.5194/hess-23-4323-2019.", "checked"),
    ("Kraft, B., et al. (2025). CH-RUN: a deep-learning-based spatially contiguous runoff reconstruction for Switzerland. Hydrology and Earth System Sciences 29, 1061-1082. (Cited as related work: a deep-learning discharge product for Switzerland; not used as data in this report.)", "checked"),
    ("Kratzert, F., Klotz, D., Brenner, C., Schulz, K., Herrnegger, M. (2018). Rainfall-runoff modelling using long short-term memory networks. Hydrology and Earth System Sciences 22, 6005-6022. doi:10.5194/hess-22-6005-2018.", "checked"),
    ("Kratzert, F., et al. (2019). Toward improved predictions in ungauged basins: exploiting the power of machine learning. Water Resources Research 55, 11344-11354. doi:10.1029/2019WR026065.", "checked"),
    ("Linsbauer, A., et al. (2021). The new Swiss Glacier Inventory SGI2016. Frontiers in Earth Science 9, 704189. doi:10.3389/feart.2021.704189.", "checked"),
    ("Livingstone, D. M., Imboden, D. M. (1989). Annual heat balance and equilibrium temperature of Lake Aegeri, Switzerland. Aquatic Sciences 51, 351-369. doi:10.1007/BF00877177.", "checked"),
    ("MeteoSwiss. Product documentation RhiresD, RprelimD and TabsD (daily gridded rain and temperature, 1 km).", "checked (documents found, content read in summary only)"),
    ("Nash, J. E., Sutcliffe, J. V. (1970). River flow forecasting through conceptual models, part I. Journal of Hydrology 10, 282-290. doi:10.1016/0022-1694(70)90255-6.", "checked"),
    ("Oudin, L., et al. (2005). Which potential evapotranspiration input for a lumped rainfall-runoff model? Part 2. Journal of Hydrology 303, 290-306. doi:10.1016/j.jhydrol.2004.08.026.", "checked"),
    ("Padron, R. S., Zappa, M., Bernhard, L. (2025). Extended-range forecasting of stream water temperature with deep-learning models. Hydrology and Earth System Sciences 29, 1685-1702. (Earlier files of this project cited it under another first author; corrected here.)", "checked"),
    ("Rahmani, F., et al. (2021). Exploring the exceptional performance of a deep learning stream temperature model and the value of streamflow data. Environmental Research Letters 16, 024025. doi:10.1088/1748-9326/abd501.", "checked"),
    ("Roberts, D. R., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. Ecography 40, 913-929. doi:10.1111/ecog.02881.", "checked"),
    ("Seibert, J., Vis, M. J. P. (2012). Teaching hydrological modeling with a user-friendly catchment-runoff-model software package (HBV-light). Hydrology and Earth System Sciences 16, 3315-3325. doi:10.5194/hess-16-3315-2012.", "checked"),
    ("Shen, C., et al. (2023). Differentiable modelling to unify machine learning and physical models for geosciences. Nature Reviews Earth and Environment 4, 552-567. doi:10.1038/s43017-023-00450-9.", "checked"),
    ("Toffolon, M., Piccolroaz, S. (2015). A hybrid model for river water temperature as a function of air temperature and discharge. Environmental Research Letters 10, 114011. doi:10.1088/1748-9326/10/11/114011.", "checked"),
    ("Tsai, W.-P., et al. (2021). From calibration to parameter learning: harnessing the scaling effects of big data in geoscientific modeling. Nature Communications 12, 5988. doi:10.1038/s41467-021-26107-z.", "checked"),
    ("Viviroli, D., Zappa, M., Gurtz, J., Weingartner, R. (2009). Continuous simulation for flood estimation in ungauged mesoscale catchments of Switzerland, parts I and II (Part II: Viviroli, Mittelbach, Gurtz, Weingartner). Journal of Hydrology 377, 191-207 and 208-225. doi:10.1016/j.jhydrol.2009.08.022 (part II). Author order of Part I as in the search result: Viviroli, Zappa, Schwanbeck, Gurtz, Weingartner.", "checked, page range of Part I to be confirmed"),
    ("BAFU fact sheets of the regulated lakes; BFE hydropower statistics; Gewasserschutzgesetz (GSchG) Art. 31 on residual flows.", "not checked (not opened in this report)"),
]
table([["Reference", "Status"]] + [[r, s] for r, s in refs], [14 * cm, 3 * cm])
P("Files of the project behind the numbers", H3)
table([["Content", "File"],
       ["Models description", "documents/2026-12-21_models_description.md"], ["System review and comparison with literature", "documents/2026-12-21_system_review.md"],
       ["Hybrid test", "documents/2026-12-21_hybrid_aare_test.md; data/Level2/hybrid/"], ["Validation by system", "data/Level2/report/validation_by_system.csv"],
       ["Four events", "data/Level2/report/mitigation_events.json"], ["Without lakes", "data/Level2/no_lakes_stations.csv; data/Level2/hybrid/no_lakes_scores.csv"],
       ["Figures of this report", "src/report_figures.py; figures/report_*.png"], ["This report", "src/report_pdf.py"]], [7 * cm, 10 * cm])

doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                        title="WL_management report, version 6 (AI generated, reviewed once)", author="AI assistant (Claude)")
doc.build(story, onFirstPage=footer, onLaterPages=footer)
print("wrote", OUT)
