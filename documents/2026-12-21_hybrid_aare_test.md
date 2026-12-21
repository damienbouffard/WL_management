# Test of a hybrid model on the Aare down to Thun (21 December 2026)

Code: `src/hybrid_aare.py` (model, training), `src/hybrid_aare_eval.py` (evaluation). Outputs: `data/Level2/hybrid/`, `figures/hybrid_aare_thun.png`. GLAMOS mass balance and volume change were added to `data/Level0/glamos/`.

## 1. Question

Is a model that conserves water and represents snow, ice, soil, groundwater and lakes a better basis than a purely statistical model for questions beyond the observed record? The test uses the criteria of process understanding, not only fit.

## 2. Design

- **Hybrid model.** Nine elevation bands with snow and glacier ice (degree-day, seasonal melt factor), soil store, two groundwater stores, a hydropower reservoir (stores part of the summer runoff, releases it in winter), a firn rule (snow surviving to 1 October becomes glacier storage), and a precipitation increase with elevation that preserves the catchment mean. A network sets the 17 parameters from 28 catchment descriptors (differentiable parameter learning). Three networks are averaged.
- **Lakes.** Brienz and Thun by water balance. The outflow is a function of level, inflow (of the day and mean of 7 days) and season, fitted on the training years; it cannot decrease with level or inflow.
- **Units.** Aare at Brienzwiler, Lütschine, Kander (Emdthal), Simme (Latterbach, modeled only) and two incremental areas, routed through the lakes to Thun.
- **Left out of training.** All 18 stations connected to the Aare at Thun (125 stations remain), and the warm, dry years 2003, 2011, 2015, 2018 and 2022 for every station. Years after 2023 are never used.
- **Declared calibration on glaciers.** The loss contains a term on the national mean annual balance of the GLAMOS reference glaciers (per hydrological year), for training catchments with at least 3 km2 of ice and training years only. The geodetic balances used in the check below are a different dataset, but the reference glaciers include some in the Aare basin (a small share of about 30 glaciers), so the check is not fully independent.
- **Reference.** LightGBM (features V8) trained on the same stations and years.
- **Not included.** Water temperature (no heat budget yet).

Versions: v1 (first run), v2 (+ firn rule, monotone lake rule), v3 (+ inflow in the lake rule, precipitation gradient, glacier term; the version reported below). Results of v1 and v2 are in `data/Level2/hybrid/v1` and `v2`.

## 3. Results (version 3)

**Discharge, Nash-Sutcliffe efficiency (NSE).** Warm dry years / 2024-2026:

| Station | LightGBM | Hybrid |
|---|---|---|
| Aare Thun, lumped | 0.81 / 0.82 | 0.82 / 0.83 |
| Aare Thun, through both lakes | 0.81 / 0.82 | 0.76 / 0.78 |
| Aare Ringgenberg, through Brienz | 0.69 / 0.70 | 0.62 / 0.69 |
| Aare Brienzwiler (hydropower) | 0.16 / 0.26 | 0.13 / 0.26 |
| Lütschine Gsteig | 0.89 / 0.91 | 0.83 / 0.86 |
| Kander Emdthal | 0.84 / 0.88 | 0.76 / 0.80 |
| 125 other stations (median) | 0.84 / 0.84 | 0.70 / 0.73 |

- Loss of NSE from the training years to the warm dry years at the 125 other stations: LightGBM 0.876 to 0.837 (-0.039), hybrid 0.725 to 0.697 (-0.028). In version 2 the hybrid loss was -0.015: the glacier term and precipitation gradient cost some skill.
- **Low flows** (5 % quantile): hybrid +35 % (median, other stations) against +14 % for LightGBM; at Thun +49 % (lumped) and +27 % (through the lakes) against +20 %.
- Mean annual maximum at the five Aare stations: hybrid -5 to -29 %, LightGBM -17 to -45 %.

**Lakes (outflow NSE, warm dry years; level RMSE).**

| | Rule with observed upstream flows | Rule with hybrid inflow | Seasonal mean level (level only) |
|---|---|---|---|
| Brienz outflow NSE | 0.96 | 0.62 | |
| Thun outflow NSE | 0.91 | 0.76 | |
| Brienz level RMSE | 0.14 m | 0.24 m | 0.19 m |
| Thun level RMSE | 0.20 m | 0.22 m | 0.075 m |

With the right inflow the rule reproduces the outflow well (version 2 rule: 0.72 at Brienz with hybrid inflow, now 0.62 because the inflow at Brienzwiler became worse). The level of Thunersee, held in a narrow band by the operators, cannot be reproduced in a free run: an error of 0.2 m is about one day of inflow, so the inflow would have to be right to 1 %. The product to use is the outflow.

**Independent or nearly independent checks**

| Check | Hybrid v3 (v2) | LightGBM input (degree-day snow) |
|---|---|---|
| Snow water equivalent against CAMELS-CH, 1 April, correlation / ratio, Brienzwiler and Lütschine | 0.99 / 0.85 and 0.97 / 1.04 (0.99 / 0.79 and 0.98 / 1.07) | 0.42 / 2.7 and 0.44 / 3.3 |
| Glacier balance 2010-2024 against GLAMOS geodetic, Thun basin (m w.e. per year) | -0.92 against -1.07 (v2: -1.76) | no glacier model |
| Same, Brienzwiler / Lütschine / Kander | -0.77 / -0.88 / -1.14 against -1.09 / -0.94 / -1.05 | |
| Rain +10 %: days with less water | 0 % | 1 to 4 % (at all five stations) |
| Air temperature +2 K: annual volume | +1 to +11 % | -2 to -8 % |
| Air temperature +2 K: runoff earlier by | 4 to 9 days | 5 to 10 days |

- Glacier melt is now within 0.3 m of the geodetic value at all four points (v2: up to 1 m too high). This is the effect of the declared calibration term and of the precipitation gradient, not an independent confirmation.
- The snow check is no longer fully independent (the firn rule was added after the first check).
- The +2 K increase of volume is the extra glacier melt (glacier area fixed); it is plausible in sign for glacierized basins and small in the lowland-dominated Kander.

## 4. Assessment

- On discharge, the hybrid is **not better**. It equals LightGBM at the lumped outlet (Thun), and is below it at the smaller stations and through the lake chain, by 0.05 to 0.14 NSE; low flows are overestimated.
- It does better on **process criteria**: snow, a monotone response to rain (never less water with more rain), glacier balance close to measurements, a smooth series without day-to-day noise.
- The two defects found in version 2 are repaired in their own terms: glacier melt (now within 0.3 m w.e.) and the lake rule (outflow NSE 0.91 to 0.96 with correct inflow). The price is lower skill of the discharge model itself, in particular at the hydropower-regulated Brienzwiler.
- One basin and five gauges are too few for a general statement.
- The production models are unchanged.

## 5. Scenario: the lakes removed (`src/hybrid_no_lakes.py`, `figures/hybrid_no_lakes.png`)

The only independent estimate is the reconstruction from measured storage (observed discharge plus A dh/dt of the upstream lakes, as in `no_lakes.py`; it leaves out lake evaporation and rain on the lake). The hybrid removes the lakes by summing its tributary units. The tree model A gives a natural flow of the whole catchment. Ratios are against the observed discharge, 2000-2025 (one implausible value of 0 m3/s in the 2025 record of Ringgenberg is left in).

| | Ringgenberg flood / low flow | Thun flood / low flow |
|---|---|---|
| Reconstruction (no lakes / observed) | +17 % / -15 % | +19 % / -11 % |
| Hybrid, lakes removed against hybrid with lakes | +19 % / -1 % | +22 % / -3 % |
| NSE of the lake-free daily flow against the reconstruction: hybrid / tree model A | 0.75 / 0.79 | 0.85 / 0.86 |

- The hybrid gives the **flood effect of the lakes** (annual maximum +19 to +22 % against +17 to +19 %) but **not the low-flow effect** (-1 to -3 % against -11 to -15 %): the fitted outflow rule does not release stored water in dry periods.
- Absolute peaks of the hybrid are low by about 20 %; the effect is therefore computed between two hybrid runs.
- As an estimate of the lake-free daily flow the tree model is as good (NSE 0.86 against 0.85). Its value as a scenario tool is limited: it has no "with lakes" version, so the effect cannot be computed in the same framework. Its natural flow is also biased low in peaks by a similar amount to the lake effect, so a comparison with the observed discharge says nothing.
- The outflow rule was fitted on the same years, so the comparison is in-sample for the rule (the units themselves never saw these stations).

## 6. Next steps

1. Low flows of the hybrid: groundwater and diversions (Brienzwiler is strongly affected by hydropower); a longer training with more groundwater structure.
2. Blend of the hybrid with LightGBM, weights fixed on development data (not yet run).
3. Water temperature with a heat budget (air2stream as baseline and as possible core).
4. A larger test: other basins with lakes and glaciers (Reuss to Lucerne, Rhône to Lake Geneva).
