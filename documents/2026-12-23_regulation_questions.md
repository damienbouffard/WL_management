# Questions on lake regulation rules (draft, 23 December 2026)

Purpose. The mitigation module (model E of the project report) replays past events with a changed lake outflow. It currently uses the limits printed in the BAFU regulation fact sheets and a fitted response of outflow to level (slope dQ/dh). The questions below ask the authorities and operators for the actual rules, so that the replay follows the real operation and its proposals can be judged by those who operate the lakes.

This draft was written by an AI assistant from the content of the project code and report. It has not been reviewed by the project lead. Statements about what the module assumes are taken from `src/dashboard/index.html` (constants `RULES`, `PORT`, `MURG_MAX`) and from the project report; they should be checked before the document is sent.

## 1. General questions (all lakes)

1. Is there a binding regulation (Reglement, règlement de régulation) for the lake? Who approved it, in which year, and is a current text available (PDF)?
2. Which quantity does the rule prescribe: outflow as a function of level and day of the year, gate positions, a maximum or minimum outflow, a level band, or a mixture?
3. Which person or office decides on a manoeuvre, and which information (forecasts, gauges, thresholds) do they use? Is a forecast-based procedure in place, and with what lead time?
4. What are the legal and practical limits of a manoeuvre: maximum outflow, maximum rate of change of outflow (m3/s per hour or per day), minimum outflow, level limits during navigation season, shore and infrastructure limits?
5. Which downstream stations or sections limit the outflow (for example flood thresholds of a river reach), and what are their values?
6. Are preventive lowering of the level before an expected flood, and extra release to support low flows, allowed in the rule? Under which conditions and to which level?
7. Are the historical outflow series (daily or hourly) and the gate or weir records available to the project? Is the published BAFU outflow measured or computed from level and gate position?
8. What is the response time of the lake to a change of outflow in practice (for example hours until the level changes by 1 cm)? The project fits a slope dQ/dh of 3 to 60 days of response time; we would like to replace it with the real stage-discharge relation.
9. Are there agreements with hydropower operators, shipping, nature conservation or neighboring countries that modify the rule in practice?
10. Whom should we cite as the source of the rule, and may the dashboard show a summary of it?

## 2. Lake-specific questions

### Lake Lucerne (Vierwaldstättersee, Nadelwehr at Lucerne)

- The module uses a maximum outflow of 430 m3/s at Lucerne and a residual outflow of 12 m3/s when the level is below 433.45 m a.s.l. (from the BAFU sheet). Are these figures current?
- How is the needle weir operated in a flood: at which levels are needles removed, and how fast can the outflow be raised?
- In the July 2021 flood the level reached 434.92 m. Which manoeuvres were made in the days before, and which were possible but not used? The replay found no admissible action that helps; we would like to know whether the operators agree and why.
- Is a pre-release of Lake Sarnen or of the Reuss with Lake Zug and the Lorze considered in the rule?

### Lake Zurich (Zürichsee, Limmat)

- The module uses a lowest level of 405.45 m a.s.l. for extra release and a minimum outflow of 30 m3/s into the Limmat (1977 regulation by the cantons of Zurich, Schwyz, St. Gallen and Aargau). Is the minimum a rule, a target or a convention?
- In summer 2026 the level fell to 405.23 m on 7 October. Which decisions were taken, and by whom, when the level approached 405.45 m? Is there a procedure for a lower limit, and what are the consequences (shipping, shore, ecology)?
- How is the rule for each day of the year (level and outflow) defined, and can we have the table?

### Lakes at the foot of the Jura (Murten, Neuchâtel, Biel; Port weir)

- The module treats the three lakes as one reservoir with a single lever (the Port weir at the outlet of Lake Biel) and limits the Aare at Murgenthal to 850 m3/s. Is this the current rule, and how is it applied in practice with the forecast-based regulation introduced in 2008?
- What are the maximum and minimum outflows at Port and the allowed rate of change?
- During the flood of August 2005 the module proposes to lower Brienz and Thun by 60 and 120 m3/s and to raise the outflow of Biel by 190 m3/s from seven days before the peak. Would a manoeuvre of this size have been compatible with the rule, with the canal capacity (340 m3/s from Lake Brienz is a figure in the sheet) and with the agreement between the operators of the three lakes?

### Lakes Brienz and Thun (canton of Bern)

- The module uses for Lake Brienz an outflow curve with all gates open (40 m3/s at 563.00 m, 225 m3/s at 565.00 m), a maximum of 340 m3/s and no extra release below 562.80 m; for Lake Thun no extra release below 557.00 m. Please confirm or replace these values.
- Who decides on the release from Thun, and how is the Aare at Bern protected during a release (the sheet says it must not rise during a release)?
- Is a joint operation of the two lakes with Lake Biel foreseen in the rule?

### Lake Geneva (Seujet) and Lago di Lugano

- The BAFU sheets used by the project do not describe the regulation of Lake Geneva. Which text applies (Seujet dam, international or intercantonal agreement), and which limits (level band, maximum and minimum outflow at Geneva)? The outflow rule fitted from the record has a cross-validated NSE of only 0.56 for Lake Geneva, so a documented rule would help most here.
- For Lago di Lugano: please confirm the convention between Switzerland and Italy (SR 0.721.325), the regulation schedule by day of the year, and the minimum and maximum outflow at Ponte Tresa.

### Smaller regulated lakes (Zug, Sarnen, Hallwil and others)

- For each lake in the dashboard without a documented rule, which rule applies and who operates the outlet? The project reports in the dashboard that no rule is documented in the fact sheets used.

## 3. Questions on low flows and residual flows

1. Where does the law or a concession require a residual flow downstream of a lake outlet (Waters Protection Act, art. 31, based on Q347)? Which value applies at each outlet?
2. Which stations are used by the cantons to judge low-water conditions, and which thresholds trigger measures (for example restrictions on water withdrawal)?
3. Is there a priority between the level of the lake (navigation, shores, ecology) and the support of the river below in a drought? Who arbitrates?

## 4. What the project can offer in return

- A replay of past events (floods of 2005 and 2021, low-water periods of 2018 and 2026) with the effect of alternative manoeuvres, as a basis for discussion. These are hindsight analyses with perfect knowledge of the weather: they are not instructions.
- Estimates of the water to store or retain per lake and per year (flood and drought).
- A dashboard with daily state of lakes and rivers, thresholds and model quality.

## 5. Suggested contacts (to be completed by the project lead)

| Lake | Likely office | Contact |
|---|---|---|
| Lakes Brienz, Thun | Office of Water and Waste, canton of Bern | |
| Lakes Murten, Neuchâtel, Biel | Port weir regulation, canton of Bern, with cantons Neuchâtel, Fribourg, Vaud | |
| Lake Lucerne | Canton of Lucerne, with cantons Uri, Schwyz, Obwalden, Nidwalden | |
| Lake Zurich | Canton of Zurich, with cantons Schwyz, St. Gallen, Aargau | |
| Lake Geneva | To be established (Geneva, Vaud, Valais) | |
| Lago di Lugano | Canton of Ticino, Swiss-Italian commission | |
| All lakes | Federal Office for the Environment (BAFU), hydrology division | |

The assignment of offices is from general knowledge of the AI assistant and was not verified.
