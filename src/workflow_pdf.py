"""One-page PDF presenting the WL_management workflow, English and French.
Output: documents/2026-12-21_workflow_overview_{en,fr}.pdf"""
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
GREEN, AMBER, GREY, INK = "#2e7d32", "#e08a00", "#7a7a7a", "#1f2933"
FILL = {"done": "#e6f2e6", "wip": "#fdf0d8", "next": "#eeeeee"}
EDGE = {"done": GREEN, "wip": AMBER, "next": GREY}

T = {
"en": dict(
 title="WL_management: from data to flood and drought management of Swiss lakes and rivers",
 sub="Status of 21 December 2026. One generic pipeline for all major lakes and 173 river stations; analysis tool in hindsight, forecasts to follow.",
 cols=["1  DATA", "2  PREPARE", "3  MODEL", "4  FORECAST", "5  DECIDE"],
 boxes=[
 ("Observations", ["BAFU: level and discharge,", "  191 sites, daily 1999-2026", "BAFU: river temperature,", "  69-78 stations", "Datalakes: lake area, volume", "MeteoSwiss: rain, temperature", "  (grids to end of 2025)", "BAFU catchments, danger", "  levels, return periods,", "  regulation fact sheets"], "done"),
 ("Quality and links", ["Level0 raw data (read-only)", "Station to catchment link", "  audited against CAMELS-CH:", "  163 of 168 within 5 % area", "Lake chain checked on basin", "  geometry: Murten > Neuchâtel", "  > Biel, Brienz > Thun > Biel,", "  Walen > Zürich, Lugano >", "  Maggiore, Baldegg > Hallwil", "River network (BAFU reaches)"], "done"),
 ("Hydrology model", ["Lake balance A dh/dt =", "  Qin - Qout + (P - E) A", "  with Simstrat evaporation", "Natural flow, 9129 catchments:", "  regional LightGBM v5 with", "  band snow; NSE 0.70 on unseen", "  stations and years, 0.80 with", "  local calibration", "River temp. v2: 1.5 °C unseen,", "  0.8 °C calibrated (test 24-26)", "Outflow reconstructed where", "  no station (Murten, Neuchâtel)"], "done"),
 ("Forecast, 7 days", ["ICON-CH1/CH2-EPS rain and", "  temperature (no public", "  archive: to start now)", "Model now runs to 30 Nov 2026", "  (monthly MeteoSwiss grids);", "  December not yet published", "Back-test Léman: level error", "  2.7 cm at 7 days vs 6.7 cm", "  for persistence"], "next"),
 ("Dashboard and decision", ["Map: state, model uncertainty,", "  water temperature", "Site page: 10 floods, 10 droughts,", "  calibration, legal basis", "Mitigation on the whole basin:", "  one slider per regulated lake,", "  propagation downstream", "Automatic search of the best", "  maneuver (flood or drought)", "FR / EN, current week strip"], "wip"),
 ],
 res_t="Results so far",
 res=["Lake balance closes: Léman 254.5 vs 254.4 m³/s; Léman peaks of 2021 and 2024 within 2 cm.",
      "Strict test 2024-26 (unseen stations and years): discharge NSE 0.64 -> 0.70 regional, 0.81 calibrated;",
      "  temperature error 1.84 -> 1.52 °C regional, 0.83 °C calibrated (v1 -> v2).",
      "Catchment audit: 163 of 168 stations within 5 % of CAMELS-CH area; one wrong link (Drance de Bagnes)",
      "  is already outside the training domain; lake basins nest as expected (0 cycles, 0 invalid polygons).",
      "Whole-basin optimizer: e.g. Bielersee flood, 7 sites above threshold reduced to 6 by Brienz, Thun,",
      "  Neuchâtel and Biel outflows; Walensee flood, 4 reduced to 2 (Walensee and Zürichsee)."],
 nxt_t="Next steps and open points",
 nxt=["Archive ICON and radar every day, then run the model on forecasts (needs access to the ICON storage).",
      "Fill December 2026 (stations now, grids when published) so that the current week has a model curve.",
      "Option B: fictitious retention or turbining on a river reach as an extra lever.",
      "Correct the three station-polygon area mismatches and the 21 links marked 'check'.",
      "Legal texts: validation by a lawyer; legal residual flows and the Léman regulation text to add.",
      "Open: operating rules and maximum acceptable levels agreed with the cantons.",
      "Daily refresh: update_bafu.py, then build_dashboard_data.py, then publish."],
 leg=["done", "in progress", "planned"],
 foot="Data: BAFU, MeteoSwiss, Datalakes (Eawag), CAMELS-CH. Code in src/, figures in figures/."),
"fr": dict(
 title="WL_management : des données à la gestion des crues et étiages des lacs et rivières suisses",
 sub="État au 21 décembre 2026. Une chaîne générique pour tous les grands lacs et 173 stations de rivière ; outil d'analyse a posteriori, prévisions à venir.",
 cols=["1  DONNÉES", "2  PRÉPARATION", "3  MODÈLE", "4  PRÉVISION", "5  DÉCISION"],
 boxes=[
 ("Observations", ["OFEV : niveau et débit,", "  191 sites, journalier 1999-2026", "OFEV : température des rivières,", "  69-78 stations", "Datalakes : surface, volume", "MeteoSwiss : pluie, température", "  (grilles jusqu'à fin 2025)", "Bassins OFEV, degrés de danger,", "  périodes de retour, fiches de", "  régulation"], "done"),
 ("Qualité et liens", ["Données brutes Level0 (lecture", "  seule)", "Lien station-bassin vérifié", "  avec CAMELS-CH : 163 sur 168", "  à moins de 5 % de surface", "Chaîne des lacs vérifiée par la", "  géométrie : Morat > Neuchâtel", "  > Bienne, Brienz > Thoune >", "  Bienne, Walen > Zurich, ...", "Réseau de rivières (OFEV)"], "done"),
 ("Modèle hydrologique", ["Bilan du lac A dh/dt =", "  Qin - Qout + (P - E) A", "  avec évaporation Simstrat", "Débit naturel, 9129 bassins :", "  LightGBM v4 avec neige par", "  bandes ; NSE 0,70 (stations et", "  années non vues), 0,80 calibré", "Température v2 : 1,5 °C non vu,", "  0,8 °C calibré (test 24-26)", "Sortie reconstruite sans station", "  (Morat, Neuchâtel)"], "done"),
 ("Prévision, 7 jours", ["Pluie et température ICON-", "  CH1/CH2-EPS (pas d'archive", "  publique : à démarrer)", "Modèle jusqu'au 30.11.2026", "  (grilles mensuelles", "  MeteoSwiss) ; décembre", "  pas encore publié", "Test Léman : erreur de niveau", "  2,7 cm à 7 jours contre", "  6,7 cm pour la persistance"], "next"),
 ("Tableau de bord, décision", ["Carte : état, incertitude du", "  modèle, température de l'eau", "Fiche : 10 crues, 10 étiages,", "  calage, bases légales", "Atténuation sur tout le bassin :", "  un curseur par lac régulé,", "  propagation vers l'aval", "Recherche automatique de la", "  meilleure manœuvre", "FR / EN, bandeau de la semaine"], "wip"),
 ],
 res_t="Résultats à ce jour",
 res=["Le bilan des lacs se ferme : Léman 254,5 contre 254,4 m³/s ; pointes 2021 et 2024 à 2 cm près.",
      "Test strict 2024-26 (stations et années non vues) : NSE débit 0,64 -> 0,70 régional, 0,81 calibré ;",
      "  erreur de température 1,84 -> 1,52 °C régional, 0,83 °C calibré (v1 -> v2).",
      "Audit des bassins : 163 stations sur 168 à moins de 5 % de la surface CAMELS-CH ; un lien faux",
      "  (Drance de Bagnes) est déjà hors du domaine d'entraînement ; bassins de lacs emboîtés comme attendu.",
      "Optimiseur de bassin : crue de Bienne, 7 sites au-dessus du seuil réduits à 6 ; Walen, 4 réduits à 2."],
 nxt_t="Prochaines étapes et points ouverts",
 nxt=["Archiver ICON et radar chaque jour, puis lancer le modèle sur les prévisions (accès au stockage ICON).",
      "Combler décembre 2026 (stations, puis grilles) pour avoir une courbe modèle sur la semaine en cours.",
      "Option B : retenue ou turbinage fictifs sur un tronçon de rivière comme levier.",
      "Corriger les trois écarts de surface des polygones et les 21 liens à vérifier.",
      "Textes légaux : validation par un juriste ; débits résiduels légaux et règlement du Léman à ajouter.",
      "Ouvert : règles d'exploitation et niveaux maximaux acceptables avec les cantons.",
      "Mise à jour quotidienne : update_bafu.py, build_dashboard_data.py, publication."],
 leg=["terminé", "en cours", "prévu"],
 foot="Données : OFEV, MeteoSwiss, Datalakes (Eawag), CAMELS-CH. Code dans src/, figures dans figures/."),
}


def make(lang):
    t = T[lang]
    fig = plt.figure(figsize=(11.69, 8.27))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 70); ax.axis("off")
    ax.text(2.5, 66.2, t["title"], fontsize=15, weight="bold", color=INK)
    ax.text(2.5, 63.2, t["sub"], fontsize=8.6, color="#444")

    def box(x, y, w, h, title, lines, st):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8", fc=FILL[st], ec=EDGE[st], lw=1.4))
        ax.text(x + 0.9, y + h - 1.5, title, fontsize=8.8, weight="bold", color=INK, va="center")
        for i, l in enumerate(lines):
            ax.text(x + 0.9, y + h - 3.7 - i * 1.7, l if l.startswith(" ") else "• " + l, fontsize=7.6, color="#222", va="center")

    cols = [2.5, 21.5, 40.5, 59.5, 78.5]; W = 17.5; Y = 30; H = 24
    for x, c in zip(cols, t["cols"]):
        ax.text(x + W / 2, 57.2, c, ha="center", fontsize=10.5, weight="bold", color="#555")
    for x, (ti, li, st) in zip(cols, t["boxes"]):
        box(x, Y, W, H, ti, li, st)
    for i in range(4):
        ax.add_patch(FancyArrowPatch((cols[i] + W + 0.5, Y + H / 2), (cols[i + 1] - 0.5, Y + H / 2), arrowstyle="-|>", mutation_scale=14, color="#555", lw=1.6))
    for x0, ttl, items, bullet in [(2.5, t["res_t"], t["res"], True), (51, t["nxt_t"], t["nxt"], True)]:
        ax.add_patch(FancyBboxPatch((x0, 3.5), 46.5, 21, boxstyle="round,pad=0.25,rounding_size=0.8", fc="white", ec="#bbb", lw=1))
        ax.text(x0 + 1, 22.6, ttl, fontsize=9.5, weight="bold", color=INK)
        for i, l in enumerate(items):
            ax.text(x0 + 1, 20.4 - i * 2.4, l if l.startswith(" ") else "• " + l, fontsize=6.6, color="#222")
    for i, (st, lab) in enumerate(zip(["done", "wip", "next"], t["leg"])):
        ax.add_patch(FancyBboxPatch((3 + i * 14, 0.6), 2.2, 1.5, boxstyle="round,pad=0.1", fc=FILL[st], ec=EDGE[st], lw=1.4))
        ax.text(5.8 + i * 14, 1.35, lab, fontsize=7.6, va="center")
    ax.text(97, 1.35, t["foot"], fontsize=7, ha="right", color="#666")
    out = ROOT / f"documents/2026-12-21_workflow_overview_{lang}.pdf"
    return fig, out


P2 = {
"en": dict(title="Page 2: method, scores, assumptions and limits", blocks=[
 ("Data", ["FOEN daily means: level or discharge at 191 sites (1999 to 20 Dec 2026, recent values provisional); water temperature at 69 stations.",
           "MeteoSwiss gridded daily rain and temperature (RhiresD, TabsD) to 30 Nov 2026; Simstrat lake surface temperature; Datalakes lake morphology."]),
 ("Discharge model (natural flow, all 9129 catchments)", ["Stage 1, regional: LightGBM on rain, air temperature, snow by elevation band, ice melt, potential evaporation, land cover, altitude (140 stations).",
           "Stage 2, local: seasonal correction fitted on the station's own past; optional update with the last measurement (AR(1), correlation 0.74 per day).",
           "Natural flow: in regulated, diverted or hydropower basins the model overestimates the observed flow; such stations are marked 'not evaluated'."]),
 ("Temperature model", ["LightGBM on air temperature (3 to 90 days), snow, discharge, altitude, glacier, lake share and surface temperature of the upstream lake.",
           "Nationwide version (every reach): no discharge, hydropower or karst descriptors. Local calibration only where a station exists."]),
 ("Lakes", ["Level change = (inflow - outflow + rain - evaporation) / area. Inflow from gauged tributaries plus the regional model for the ungauged part.",
           "Evaporation: Simstrat bulk formula (about 30 % uncertain). Outflow: measured, or reconstructed from the level where no gauge exists (Murten, Neuchatel)."]),
 ("Mitigation tool", ["One outflow slider per regulated lake; effects travel downstream (lake after lake, then river reaches with travel time).",
           "Outflow follows the simulated level (fitted slope and capacity), so water released early is missing later. Rules from the BAFU fact sheets; Walensee and Zug are not levers; Murten, Neuchatel and Biel share one weir (Port).",
           "Objective: minimise the VOLUME above the alert threshold (flood) or below the low-water threshold (drought), summed over all sites of the basin and over the event; lakes are weighted by their level scale.",
           "Lead time: the latest start that keeps 90 % of the reduction, to be compared with the forecast horizon (about 5 days for ICON, a few weeks for seasonal forecasts).",
           "Hindsight analysis on past events with constant lake area, perfect forecast assumed. It is not an operating instruction: rules agreed with the cantons are still open."]),
 ]),
"fr": dict(title="Page 2 : méthode, scores, hypothèses et limites", blocks=[
 ("Données", ["Moyennes journalières OFEV : niveau ou débit sur 191 sites (1999 au 20 déc. 2026, valeurs récentes provisoires) ; température de l'eau à 69 stations.",
           "Pluie et température journalières MeteoSwiss en grille (RhiresD, TabsD) jusqu'au 30 nov. 2026 ; température de surface Simstrat ; morphologie des lacs Datalakes."]),
 ("Modèle de débit (débit naturel, 9129 bassins)", ["Étape 1, régionale : LightGBM sur pluie, température de l'air, neige par tranche d'altitude, fonte de glace, évaporation potentielle, occupation du sol, altitude (140 stations).",
           "Étape 2, locale : correction saisonnière ajustée sur le passé de la station ; mise à jour possible avec la dernière mesure (AR(1), corrélation 0,74 par jour).",
           "Débit naturel : dans les bassins régulés, dérivés ou hydroélectriques, le modèle surestime le débit observé ; ces stations sont marquées « non évaluées »."]),
 ("Modèle de température", ["LightGBM sur température de l'air (3 à 90 jours), neige, débit, altitude, glacier, part de lacs et température de surface du lac amont.",
           "Version nationale (tous les tronçons) : sans débit, hydroélectricité ni karst. Calibration locale seulement là où une station existe."]),
 ("Lacs", ["Variation de niveau = (apport - sortie + pluie - évaporation) / surface. Apport : affluents jaugés plus modèle régional pour la partie non jaugée.",
           "Évaporation : formule de Simstrat (incertitude d'environ 30 %). Sortie : mesurée, ou reconstruite à partir du niveau sans station (Morat, Neuchâtel)."]),
 ("Outil de mitigation", ["Un curseur de débit de sortie par lac régulé ; les effets se propagent vers l'aval (lac après lac, puis tronçons avec temps de propagation).",
           "Le débit de sortie suit le niveau simulé (pente et capacité ajustées) : l'eau lâchée tôt manque ensuite. Règles des fiches OFEV ; Walensee et Zoug non manœuvrés ; Morat, Neuchâtel et Bienne ont un seul barrage (Port).",
           "Objectif : minimiser le VOLUME au-dessus du seuil d'alerte (crue) ou sous le seuil de basses eaux (étiage), sommé sur tous les sites du bassin et sur l'événement ; les lacs sont pondérés par leur échelle de niveau.",
           "Délai : début au plus tard qui conserve 90 % de la réduction, à comparer à l'horizon de prévision (environ 5 jours pour ICON, quelques semaines pour les prévisions saisonnières).",
           "Analyse a posteriori d'événements passés, surface des lacs constante, prévision supposée parfaite. Ce n'est pas une consigne d'exploitation : les règles avec les cantons restent à définir."]),
 ])}
SC = {"en": dict(t="Scores (test 2024-26: stations and years never seen by the model)", h=["", "Regional model", "With local calibration", "+ last measurement"],
 r=[["Discharge NSE (median, 140 stations)", "0.70", "0.81", "0.86"], ["Discharge NSE of log (low flows)", "0.75", "0.85", "0.94"],
    ["Water temperature RMSE, all year (deg C)", "1.51 (every-reach version 1.66)", "0.83", "0.51"], ["Water temperature RMSE, June to August (deg C)", "2.11", "0.94", ""],
    ["Lake inflow, weekly NSE (10 lakes, median)", "0.92", "", ""]],
 n="NSE: 1 = perfect, 0 = no better than the mean. RMSE: typical error. Error grows with the distance to the nearest gauged station: discharge NSE 0.75 within 50 km, 0.67 beyond; temperature RMSE 1.0 to 1.2 deg C."),
 "fr": dict(t="Scores (test 2024-26 : stations et années jamais vues par le modèle)", h=["", "Modèle régional", "Avec calibration locale", "+ dernière mesure"],
 r=[["NSE débit (médiane, 140 stations)", "0,70", "0,81", "0,86"], ["NSE du log du débit (étiages)", "0,75", "0,85", "0,94"],
    ["RMSE température, année (°C)", "1,51 (version tous tronçons 1,66)", "0,83", "0,51"], ["RMSE température, juin à août (°C)", "2,11", "0,94", ""],
    ["Apport aux lacs, NSE hebdo (10 lacs, médiane)", "0,92", "", ""]],
 n="NSE : 1 = parfait, 0 = pas mieux que la moyenne. RMSE : erreur typique. L'erreur augmente avec la distance à la station jaugée la plus proche : NSE du débit 0,75 à moins de 50 km, 0,67 au-delà ; RMSE température 1,0 à 1,2 °C."),
}
LEG = {"en": ("Map colours and legal basis", ["State: green = normal; triangles up = flood danger levels 1 to 4 (FOEN); down = low water (Q347, NM7Q). Uncertainty mode: typical station error.",
         "Alert thresholds and return periods come from FOEN; residual flow rules (Waters Protection Act) are summarised, not validated by a lawyer.",
         "English texts are not reviewed by a native speaker."]),
       "fr": ("Couleurs de la carte et bases légales", ["État : vert = normal ; triangles vers le haut = degrés de danger de crue 1 à 4 (OFEV) ; vers le bas = basses eaux (Q347, NM7Q). Mode incertitude : erreur typique de la station.",
         "Seuils d'alerte et périodes de retour : OFEV ; débits résiduels (loi sur la protection des eaux) résumés, non validés par un juriste.",
         "Les textes anglais n'ont pas été relus par un anglophone."])}


def page2(lang):
    fig = plt.figure(figsize=(11.69, 8.27)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 70); ax.axis("off")
    ax.text(2.5, 66, P2[lang]["title"], fontsize=15, weight="bold", color=INK)
    y = 62
    for ttl, ls in P2[lang]["blocks"]:
        ax.text(2.5, y, ttl, fontsize=8.6, weight="bold", color=GREEN); y -= 1.9
        for l in ls:
            ax.text(3.5, y, "• " + l, fontsize=6.7, color="#222"); y -= 1.7
        y -= 0.7
    sc = SC[lang]; y -= 0.5
    ax.text(2.5, y, sc["t"], fontsize=8.6, weight="bold", color=GREEN); y -= 2.2
    xs = [3.5, 42, 66, 86]
    for x, h in zip(xs, sc["h"]):
        ax.text(x, y, h, fontsize=7, weight="bold")
    y -= 1.2; ax.plot([3, 97], [y, y], color="#bbb", lw=0.8); y -= 1.7
    for r in sc["r"]:
        for x, c in zip(xs, r):
            ax.text(x, y, c, fontsize=6.8)
        y -= 1.8
    ax.text(3.5, y - 0.2, sc["n"], fontsize=6.3, color="#555", wrap=True); y -= 4
    ttl, ls = LEG[lang]
    ax.text(2.5, y, ttl, fontsize=8.6, weight="bold", color=GREEN); y -= 1.9
    for l in ls:
        ax.text(3.5, y, "• " + l, fontsize=6.7, color="#222"); y -= 1.7
    return fig


M3 = {
"en": dict(title="Page 3: the models, from inputs to outputs", cols=["INPUTS", "MODEL", "OUTPUTS"], rows=[
 ("A  Discharge, regional\n(all 9129 catchments)",
  ["Daily rain and air temperature (MeteoSwiss grids), averaged per catchment", "Snow store and melt by 9 elevation bands (degree-day, lapse 6.5 K/km), ice melt, potential evaporation", "Catchment descriptors: area, altitude, slope, land cover, glacier area and elevation (GLAMOS SGI2016), hydropower turbine flow and reservoir volume (BFE), weekday and holiday flags"],
  ["LightGBM (gradient-boosted trees) predicting specific discharge (sqrt scale)", "Trained on 140 FOEN stations, 1999-2025; physics enters as input features", "Validated on blocks of stations left out"],
  ["Daily natural discharge (m3/s) on every reach", "Median NSE 0.70 on unseen stations and years", "Low-flow and flood statistics"]),
 ("B  Discharge, local\ncalibration (gauged)",
  ["Regional prediction at the station", "The station's own measured history (before the test period)"],
  ["Ridge regression of the residual on season (2 harmonics), the prediction and the working-week cycle (Saturday, Sunday and holidays, winter/summer), in log space", "Optional: carry the last observed residual forward (decays 0.74 per day)"],
  ["Calibrated discharge: NSE 0.81", "With last measurement 1 day old: 0.86", "Volume bias 15 % to 6 %"]),
 ("C  Water temperature\n(all reaches)",
  ["Air temperature averaged over 3 to 90 days, snow, melt", "Altitude bands, land cover, glacier area and elevation (SGI2016), hydropower turbine flow and reservoirs", "Temperature of the nearest upstream lake (Simstrat); lake share of the catchment"],
  ["LightGBM trained on 69 FOEN temperature stations, monotone in air temperature", "Local version also uses measured discharge and hydropower/karst descriptors; stage 2 corrects the station offset by season"],
  ["Daily water temperature (deg C)", "RMSE 1.65 (every reach), 1.52 (station descriptors), 0.83 (calibrated), 0.51 (last measurement)"]),
 ("D  Lakes\n(water balance)",
  ["Inflow: gauged tributaries plus model A for the rest", "Rain on the lake, evaporation (Simstrat bulk formula)", "Lake area and observed or reconstructed outflow"],
  ["dh/dt = (Qin - Qout + (P - E) A) / A", "Outflow reconstructed from level where no gauge exists"],
  ["Lake level and inflow (weekly NSE 0.92 against independent inflow)", "Level change with a given outflow"]),
 ("E  Mitigation\n(what-if)",
  ["Observed event (flood or drought)", "Outflow slider per regulated lake; limits from regulation fact sheets"],
  ["Same balance D replayed with the new outflow; effect routed downstream with a travel time", "OBJECTIVE: minimise the volume above the alert threshold (flood) or below the low-water threshold (drought), over the whole basin and the event", "Search over start day, duration and outflow of every regulated lake; then the latest start keeping 90 % of the gain"],
  ["Level and discharge with and without action", "Exceedance volume before and after (hm3)", "Lead time: latest start (days before the peak) vs forecast horizon", "Hindsight analysis, not an instruction"]),
 ]),
"fr": dict(title="Page 3 : les modèles, des entrées aux sorties", cols=["ENTRÉES", "MODÈLE", "SORTIES"], rows=[
 ("A  Débit, régional\n(9129 bassins)",
  ["Pluie et température de l'air journalières (grilles MeteoSwiss), moyennées par bassin", "Neige et fonte par 9 tranches d'altitude (degré-jour, gradient 6,5 K/km), fonte de glace, évaporation potentielle", "Descripteurs : surface, altitude, pente, occupation du sol, surface et altitude des glaciers (GLAMOS SGI2016), débit turbinable et volume des retenues (OFEN), jours de semaine et fériés"],
  ["LightGBM (arbres de décision boostés) sur le débit spécifique (échelle racine)", "Entraîné sur 140 stations OFEV, 1999-2025 ; la physique entre comme variables d'entrée", "Validé sur des blocs de stations mises de côté"],
  ["Débit naturel journalier (m3/s) sur chaque tronçon", "NSE médian 0,70 (stations et années non vues)", "Statistiques de crue et d'étiage"]),
 ("B  Débit, calibration\nlocale (stations)",
  ["Prédiction régionale à la station", "Historique mesuré de la station (avant la période de test)"],
  ["Régression ridge du résidu sur la saison (2 harmoniques), la prédiction et le cycle de la semaine (samedi, dimanche et fériés, hiver/été), en log", "Option : prolonger le dernier résidu observé (décroît de 0,74 par jour)"],
  ["Débit calibré : NSE 0,81", "Avec la mesure de la veille : 0,86", "Biais de volume 15 % à 6 %"]),
 ("C  Température de l'eau\n(tous les tronçons)",
  ["Température de l'air moyennée sur 3 à 90 jours, neige, fonte", "Tranches d'altitude, occupation du sol, surface et altitude des glaciers (SGI2016), débit turbinable et retenues", "Température du lac amont le plus proche (Simstrat) ; part de lacs du bassin"],
  ["LightGBM entraîné sur 69 stations de température OFEV, monotone en température de l'air", "La version locale utilise aussi le débit mesuré, l'hydroélectricité et le karst ; l'étape 2 corrige le décalage de la station par saison"],
  ["Température journalière de l'eau (°C)", "RMSE 1,65 (tous tronçons), 1,52 (descripteurs de station), 0,83 (calibré), 0,51 (dernière mesure)"]),
 ("D  Lacs\n(bilan hydrique)",
  ["Apport : affluents jaugés plus modèle A pour le reste", "Pluie sur le lac, évaporation (formule de Simstrat)", "Surface du lac, débit de sortie mesuré ou reconstruit"],
  ["dh/dt = (Qin - Qout + (P - E) A) / A", "Sortie reconstruite à partir du niveau sans station"],
  ["Niveau et apport du lac (NSE hebdo 0,92 contre l'apport indépendant)", "Variation de niveau pour une sortie donnée"]),
 ("E  Mitigation\n(et si)",
  ["Événement observé (crue ou étiage)", "Curseur de sortie par lac régulé ; limites des fiches de régularisation"],
  ["Même bilan D rejoué avec la nouvelle sortie ; effet propagé vers l'aval avec un temps de transfert", "OBJECTIF : minimiser le volume au-dessus du seuil d'alerte (crue) ou sous le seuil de basses eaux (étiage), sur tout le bassin et l'événement", "Recherche sur le jour de début, la durée et la sortie de chaque lac régulé ; puis début au plus tard conservant 90 % du gain"],
  ["Niveau et débit avec et sans action", "Volume de dépassement avant et après (hm3)", "Délai : début au plus tard (jours avant la pointe) contre horizon de prévision", "Analyse a posteriori, pas une consigne"]),
 ]),
}
NOTE3 = {"en": "Discharge (A, B) and temperature (C) are modelled separately. Temperature uses discharge only where it is measured (local version); a joint model is a next step. A quantile-quantile plot of model against measurement is on every river page. Models tested but not in use (LSTM, hybrid) are on page 5.",
         "fr": "Le débit (A, B) et la température (C) sont modélisés séparément. La température n'utilise le débit que là où il est mesuré (version locale) ; un modèle joint est une étape suivante. Un diagramme quantile-quantile modèle contre mesure figure sur chaque page de rivière. Les modèles testés mais non utilisés (LSTM, hybride) sont page 5."}


def page3(lang):
    fig = plt.figure(figsize=(11.69, 8.27)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 70); ax.axis("off")
    m = M3[lang]; ax.text(2.5, 66, m["title"], fontsize=15, weight="bold", color=INK)
    xs = [(2.5, 34), (39.5, 30), (74.5, 23)]
    for (x0, w), c in zip(xs, m["cols"]):
        ax.text(x0 + w / 2, 63.6, c, fontsize=9, weight="bold", ha="center", color="#555")
    import textwrap
    H, y = 9.4, 59.6
    for ttl, a, b, c in m["rows"]:
        yb = y - H
        for (x0, w), items, st in zip(xs, [a, b, c], ["done", "wip", "done"]):
            ax.add_patch(FancyBboxPatch((x0, yb), w, H, boxstyle="round,pad=0.15,rounding_size=0.6", fc=FILL[st], ec=EDGE[st], lw=1))
            yy = y - 1.5
            for it in items:
                for k, ln in enumerate(textwrap.wrap(it, int(w * 1.5))):
                    ax.text(x0 + 0.8, yy, ("• " if k == 0 else "  ") + ln, fontsize=6.1, color="#222", va="top"); yy -= 1.05
                yy -= 0.25
        ax.text(2.5, y + 0.6, ttl.replace("\n", " "), fontsize=7.6, weight="bold", color=GREEN, va="bottom")
        for x0, w in xs[:2]:
            ax.add_patch(FancyArrowPatch((x0 + w + 0.2, yb + H / 2), (x0 + w + 3.3, yb + H / 2), arrowstyle="-|>", mutation_scale=9, color="#555", lw=1.2))
        y = yb - 2.0
    ax.text(2.5, 1.4, "\n".join(textwrap.wrap(NOTE3[lang], 190)), fontsize=6.6, color="#333", va="center")
    return fig


P4 = {
"en": dict(title="Page 4: hindcast or forecast, and comparison with published models",
 h1="How the model runs today: a reconstruction of the past, not a forecast",
 t1=[["What is shown", "Inputs used for day J", "Forecast?"], ["Regional curve", "measured weather up to day J, catchment descriptors", "no"],
     ["Calibrated curve", "same, plus a correction learned on the station's past", "no"], ["Score with last measurement", "same, plus discharge measured on J-1; weather of day J taken as known", "no"],
     ["Mitigation", "past event, everything known in advance", "no"]],
 b1=["The weather forcing ends on 30 November 2026. To forecast, ICON rain and temperature replace measured weather for the coming days; the model is unchanged.",
     "1 to 2 days ahead, the result would rest mostly on the last measurement and past rain; around 5 days, on the quality of the rain forecast. Scores will be lower than those below."],
 h2="Comparison with simple baselines (our test, 2024-26) and with published work",
 t2=[["Discharge, median NSE", "Value"], ["Climatology / persistence 1 day / 7 days", "0.07 / 0.72 / 0.14"], ["This work: regional / calibrated / + last measurement", "0.70 / 0.81 / 0.86"],
     ["LSTM, USA, ungauged (Kratzert et al. 2019)", "0.69"], ["LSTM on our data, 3 networks (same test); blend with this work", "0.69 / 0.71"], ["LSTM / PREVAH, Switzerland (CH-RUN, HESS 2025)", "0.76 / 0.72"], ["PREVAH calibrated / validation (Viviroli et al. 2009)", "0.75 / 0.72"]],
 t3=[["Water temperature, RMSE (deg C)", "Value"], ["Climatology / persistence 1 day / 7 days", "1.79 / 0.62 / 1.51"], ["This work: regional / calibrated (median station)", "1.15 / 0.79"],
     ["LSTM, USA, unmonitored basins (Rahmani et al. 2021)", "1.13"], ["Deep learning forecast, Swiss unseen stations (Padrón et al. 2025)", "1.15 to 1.47"]],
 n=["Orders of magnitude only: catchments, years, weather data and test designs differ. Literature values come from search summaries and were not all checked in the papers (the HESS publisher blocks automated reading); only the references of the report are verified.",
    "In ungauged basins this work is probably slightly below the best LSTM models. Weak point: extremes (median error about 31 % on the mean annual flood, 29 % on low flows)."]),
"fr": dict(title="Page 4 : reconstitution ou prévision, et comparaison avec les modèles publiés",
 h1="Fonctionnement actuel : une reconstitution du passé, pas une prévision",
 t1=[["Ce qui est montré", "Entrées utilisées pour le jour J", "Prévision ?"], ["Courbe régionale", "météo mesurée jusqu'au jour J, descripteurs du bassin", "non"],
     ["Courbe calibrée", "idem, plus une correction apprise sur le passé de la station", "non"], ["Score avec la dernière mesure", "idem, plus le débit mesuré à J-1 ; météo du jour J supposée connue", "non"],
     ["Mitigation", "événement passé, tout est connu d'avance", "non"]],
 b1=["La météo s'arrête au 30 novembre 2026. Pour prévoir, la pluie et la température ICON remplacent la météo mesurée des jours à venir ; le modèle ne change pas.",
     "À 1 ou 2 jours, le résultat reposerait surtout sur la dernière mesure et la pluie passée ; vers 5 jours, sur la qualité de la pluie prévue. Les scores seront plus bas que ci-dessous."],
 h2="Comparaison avec des références simples (notre test 2024-26) et avec les publications",
 t2=[["Débit, NSE médian", "Valeur"], ["Climatologie / persistance 1 jour / 7 jours", "0,07 / 0,72 / 0,14"], ["Ce travail : régional / calibré / + dernière mesure", "0,70 / 0,81 / 0,86"],
     ["LSTM, États-Unis, non jaugé (Kratzert et al. 2019)", "0,69"], ["LSTM sur nos données, 3 réseaux (même test) ; mélange avec ce travail", "0,69 / 0,71"], ["LSTM / PREVAH, Suisse (CH-RUN, HESS 2025)", "0,76 / 0,72"], ["PREVAH calage / validation (Viviroli et al. 2009)", "0,75 / 0,72"]],
 t3=[["Température de l'eau, RMSE (°C)", "Valeur"], ["Climatologie / persistance 1 jour / 7 jours", "1,79 / 0,62 / 1,51"], ["Ce travail : régional / calibré (station médiane)", "1,15 / 0,79"],
     ["LSTM, États-Unis, bassins sans mesure (Rahmani et al. 2021)", "1,13"], ["Prévision par apprentissage profond, stations suisses non vues (Padrón et al. 2025)", "1,15 à 1,47"]],
 n=["Ordres de grandeur seulement : bassins, années, météo et protocoles diffèrent. Valeurs publiées tirées de résumés de recherche ; à vérifier dans les articles avant citation.",
    "En bassin non jaugé, ce travail est probablement un peu sous les meilleurs LSTM. Point faible : les extrêmes (erreur médiane d'environ 31 % sur la crue annuelle moyenne, 29 % sur les bas débits)."]),
}


def page4(lang):
    d = P4[lang]; fig = plt.figure(figsize=(11.69, 8.27)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 70); ax.axis("off")
    ax.text(2.5, 66, d["title"], fontsize=14, weight="bold", color=INK)

    def table(rows, xs, y):
        for i, r in enumerate(rows):
            for x, c in zip(xs, r):
                ax.text(x, y, c, fontsize=7.2, weight="bold" if i == 0 else "normal")
            if i == 0:
                ax.plot([xs[0], 97], [y - 0.8, y - 0.8], color="#bbb", lw=0.8); y -= 0.5
            y -= 1.9
        return y

    ax.text(2.5, 61.5, d["h1"], fontsize=9.5, weight="bold", color=GREEN)
    y = table(d["t1"], [3.5, 30, 85], 58.8)
    for l in d["b1"]:
        ax.text(3.5, y - 0.3, "• " + l, fontsize=7, color="#222"); y -= 1.8
    y -= 2
    ax.text(2.5, y, d["h2"], fontsize=9.5, weight="bold", color=GREEN); y -= 2.7
    y = table(d["t2"], [3.5, 66], y) - 1.2
    y = table(d["t3"], [3.5, 66], y) - 0.8
    for l in d["n"]:
        ax.text(3.5, y, "• " + l, fontsize=6.8, color="#444"); y -= 1.8
    return fig


P5 = {
"en": dict(title="Page 5: which model is which, and which ones are in use",
 cols=["Model", "What it does", "How (one sentence)", "Status", "Result (test 2024-26)", "Decision"],
 rows=[
 ("A  Regional discharge|LightGBM, features V8 (Q v5)", "Natural discharge on every reach of Switzerland", "Gradient-boosted trees fed with weather, snow and ice melt, and catchment descriptors", "IN USE", "NSE 0.70, unseen stations and years", "Basis of the maps and the lake inflows"),
 ("B  Local calibration|Ridge regression (Q v5 local)", "Corrects A at a gauged station", "Ridge regression of the past residual on season and working-week cycle", "IN USE", "NSE 0.81 (0.86 with last measurement)", "Used on the station pages"),
 ("C  Water temperature|LightGBM (T v3)", "Temperature of every reach", "Gradient-boosted trees on air temperature, snow, lake temperature, descriptors", "IN USE", "RMSE 1.52 deg C (0.83 calibrated)", "Used on the maps and station pages"),
 ("D  Lake balance|Lake water balance", "Level and inflow of each lake", "Water balance: inflow - outflow + (rain - evaporation) over the lake area", "IN USE", "Weekly NSE 0.92 on inflow", "Basis of the mitigation tool"),
 ("E  Mitigation|Replay + optimizer", "What if the outflow had been different", "D replayed with a new outflow, routed downstream, optimizer on the exceedance volume", "IN USE", "Hindsight analysis, not a forecast", "Dashboard tool"),
 ("F  LSTM|LSTM, PyTorch (lstm_v2)", "Same task as A, with a recurrent neural network", "Network with memory; 3 networks averaged, tuned without the test set", "TESTED", "NSE 0.69 alone; 0.71 blended 30 % with A; extremes not better", "Not adopted: gain of the size of the block-choice noise"),
 ("G  Hybrid physics model|Bucket model + network (hybrid_aare)", "Same task as A, with water balance built in", "Snow, ice, soil, groundwater and lake stores; a network sets the parameters from catchment descriptors", "TESTED, Aare to Thun", "NSE 0.83 at Thun (A 0.82), 0.78 via lakes; low flows +19 to +33 %; snow, rain, glaciers right", "Not adopted; low flows and temperature to do"),
 ("H  Variants for extremes|LightGBM variants (q_v6)", "Better floods and low flows", "Weights, transformations and larger trees on A", "TESTED", "No useful gain", "Dropped"),
 ],
 flow="How they connect:  weather (rain, temperature)  >  A  >  B (at gauged stations)  >  D lakes  >  E mitigation.   Weather and A also feed C (temperature).   F, G and H are alternatives to A and are not connected to the dashboard.",
 note="Letters A to E are described on page 3. Nash-Sutcliffe efficiency (NSE): 1 is perfect, 0 is no better than the mean. Strict tests: stations and years never seen by the model."),
"fr": dict(title="Page 5 : quel modèle est lequel, et lesquels sont utilisés",
 cols=["Modèle", "Ce qu'il fait", "Comment (une phrase)", "Statut", "Résultat (test 2024-26)", "Décision"],
 rows=[
 ("A  Débit régional|LightGBM, features V8 (Q v5)", "Débit naturel sur chaque tronçon de Suisse", "Arbres de décision boostés alimentés par la météo, la fonte de neige et de glace et les descripteurs de bassin", "UTILISÉ", "NSE 0,70, stations et années non vues", "Base des cartes et des apports aux lacs"),
 ("B  Calibration locale|Régression ridge (Q v5 local)", "Corrige A à une station jaugée", "Régression ridge du résidu passé sur la saison et le cycle de la semaine", "UTILISÉ", "NSE 0,81 (0,86 avec la dernière mesure)", "Utilisé sur les pages de station"),
 ("C  Température de l'eau|LightGBM (T v3)", "Température de chaque tronçon", "Arbres de décision boostés sur la température de l'air, la neige, la température du lac, les descripteurs", "UTILISÉ", "RMSE 1,52 °C (0,83 calibré)", "Utilisé sur les cartes et les pages de station"),
 ("D  Bilan des lacs|Bilan hydrique des lacs", "Niveau et apport de chaque lac", "Bilan hydrique : apport - sortie + (pluie - évaporation) sur la surface du lac", "UTILISÉ", "NSE hebdo 0,92 sur l'apport", "Base de l'outil de mitigation"),
 ("E  Mitigation|Replay + optimizer", "Et si la sortie avait été différente", "D rejoué avec une nouvelle sortie, propagé vers l'aval, optimiseur sur le volume de dépassement", "UTILISÉ", "Analyse a posteriori, pas une prévision", "Outil du tableau de bord"),
 ("F  LSTM|LSTM, PyTorch (lstm_v2)", "Même tâche que A, avec un réseau de neurones récurrent", "Réseau à mémoire ; 3 réseaux moyennés, réglés sans le jeu de test", "TESTÉ", "NSE 0,69 seul ; 0,71 mélangé à 30 % avec A ; extrêmes pas meilleurs", "Non adopté : gain du même ordre que le bruit du choix des blocs"),
 ("G  Modèle hybride|Réservoirs + réseau (hybrid_aare)", "Même tâche que A, avec le bilan d'eau intégré", "Réservoirs de neige, glace, sol, nappe et lac ; un réseau fixe les paramètres d'après les descripteurs du bassin", "TESTÉ, Aar jusqu'à Thoune", "NSE 0,83 à Thoune (A 0,82), 0,78 via lacs ; bas débits +19 à +33 % ; neige, pluie, glaciers justes", "Non adopté ; bas débits et température à faire"),
 ("H  Variantes pour les extrêmes|Variantes LightGBM (q_v6)", "Meilleures crues et bas débits", "Pondérations, transformations et arbres plus grands sur A", "TESTÉ", "Pas de gain utile", "Abandonné"),
 ],
 flow="Enchaînement :  météo (pluie, température)  >  A  >  B (aux stations jaugées)  >  D lacs  >  E mitigation.   La météo et A alimentent aussi C (température).   F, G et H sont des alternatives à A, non reliées au tableau de bord.",
 note="Les lettres A à E sont décrites page 3. Efficacité de Nash-Sutcliffe (NSE) : 1 = parfait, 0 = pas mieux que la moyenne. Tests stricts : stations et années jamais vues par le modèle."),
}


def page5(lang):
    import textwrap
    d = P5[lang]; fig = plt.figure(figsize=(11.69, 8.27)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 70); ax.axis("off")
    ax.text(2.5, 66, d["title"], fontsize=15, weight="bold", color=INK)
    xs, ws = [2.5, 15.5, 31, 52, 61, 80], [12, 14.5, 20, 8, 18, 17.5]
    for x, c in zip(xs, d["cols"]):
        ax.text(x, 62.3, c, fontsize=8, weight="bold", color="#555")
    ax.plot([2.5, 97.5], [61.4, 61.4], color="#bbb", lw=0.8)
    y = 60.6; H = 6.4
    for r in d["rows"]:
        use = r[3].startswith(("IN USE", "UTILISÉ"))
        ax.add_patch(FancyBboxPatch((2.2, y - H + 0.4), 95.6, H - 0.5, boxstyle="round,pad=0.1,rounding_size=0.5", fc=FILL["done" if use else "wip"], ec=EDGE["done" if use else "wip"], lw=0.9))
        for k, (x, w, c) in enumerate(zip(xs, ws, r)):
            if k == 0:   # model letter and name in bold, then the algorithm or code name
                head, _, algo = c.partition("|")
                lines = textwrap.wrap(head, 15); n_head = len(lines); lines += textwrap.wrap(algo, 17)
            else:
                lines = textwrap.wrap(c, max(int(w * 1.25), 6)); n_head = 99
            for j, ln in enumerate(lines[:6]):
                sub_ = k == 0 and j >= n_head
                ax.text(x, y - 0.6 - j * 0.95, ln, fontsize=6.0 if (sub_ or k) else 7.2, weight="bold" if (k in (0, 3) and not sub_) else "normal",
                        style="italic" if sub_ else "normal", color=GREEN if (k == 3 and use) else (AMBER if k == 3 else ("#555" if sub_ else "#222")), va="top")
        y -= H + 0.3
    ax.text(2.5, y - 0.4, "\n".join(textwrap.wrap(d["flow"], 175)), fontsize=7.4, color=INK, weight="bold", va="top")
    ax.text(2.5, 2.2, "\n".join(textwrap.wrap(d["note"], 190)), fontsize=6.6, color="#333", va="center")
    return fig


if __name__ == "__main__":
    from matplotlib.backends.backend_pdf import PdfPages
    for lg in ("en", "fr"):
        f1, out = make(lg); f2 = page2(lg); f3 = page3(lg); f4 = page4(lg); f5 = page5(lg)
        with PdfPages(out) as pdf:
            pdf.savefig(f1); pdf.savefig(f2); pdf.savefig(f3); pdf.savefig(f4); pdf.savefig(f5)
        f5.savefig(Path(tempfile.gettempdir()) / f"wf5_{lg}.png", dpi=90); plt.close("all"); print(out)
