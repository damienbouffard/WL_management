# Description of the models (21 December 2026)

This document describes each model of the project: its purpose, inputs, structure, training, validation and limits. Letters A to H are those of page 5 of the workflow PDF. Scores are medians over stations and refer to stations and years never seen by the model (test 2024-2026), unless stated otherwise. Code is in `src/`; the scripts named below carry the exact definitions.

## 0. Common elements

**Forcing.** Daily 1 km precipitation (MeteoSwiss RhiresD) and air temperature (TabsD), averaged over each BAFU catchment, 1999 to 30 November 2026. Catchment descriptors: area, elevation, slope, nine hypsometric bands, land cover, glacier share and mean glacier altitude (SGI2016), hydropower turbine flow and reservoir volume (BFE), karst share.

**Elevation-band snow and ice** (`regional_features_v4.py`). Each catchment is split into nine altitude bands. The temperature of a band is the catchment mean plus 6.5 K per km of altitude difference. Precipitation falls as snow below 0 deg C, as rain above 2 deg C, with a linear transition. Snow melts at 3 mm per degree-day, ice at 6 mm per degree-day at 2,900 m. Potential evaporation follows Oudin (2005).

**Evaluation protocol.** All design choices are made on development data (spatial block cross-validation, 1999-2023). The test set (stations of other blocks, 2024-2026) is opened rarely and the number of evaluations is recorded (page 4 of the workflow, system review). Domain C is the 140 of 173 river stations that are not strongly regulated; discharge scores are given for them.

## A. Regional discharge (Q v5)

**Purpose.** Natural discharge (no lakes, diversions or hydropower) on every river reach of Switzerland, also where no gauge exists.

**Inputs.** Rain and its antecedent sums (1 to 90 days, exponentially weighted), air temperature, snow water equivalent and melt (lumped and by band), ice melt, potential evaporation and its sums, day of year, calendar (weekday, Saturday, Sunday and holiday, bridge days), catchment descriptors including hydropower and glacier share.

**Structure.** One gradient-boosted tree model (LightGBM, 500 trees, 63 leaves, learning rate 0.05, strong row and column subsampling). The target is the square root of specific discharge (mm per day), which reduces the weight of floods. A single model serves all catchments; the descriptors tell it which catchment it is predicting. Training rows are thinned to every third day.

**Training and validation.** Trained on 1999-2023 at the stations outside the block that is predicted. Production run on all stations of domain C. Median Nash-Sutcliffe efficiency (NSE) 0.70 at unseen stations and years; error on the mean annual maximum about 31 %, on the 5 % low-flow quantile about 29 %.

**Limits.** No conservation of water: the model can return more or less water than fell. No explicit state beyond engineered sums. The response to conditions outside the training range (a warmer climate, a record drought) is not constrained. The calendar features let the daily series jitter from one day to the next. The volume bias of a basin (groundwater exchange, rain undercatch) is not known to the regional model, hence model B.

## B. Local calibration (Q v5, local stage)

**Purpose.** Correct model A at a gauged station using its past record.

**Method.** Ridge regression, in log space, of the past residual on a seasonal harmonic series (two harmonics), a working-week cycle, and the level of the prediction. Fitted on the calibration years only and applied to later years. When yesterday's measurement is known, the last residual is carried forward with a daily decay (one global value).

**Result.** NSE 0.81 with calibration, 0.86 with the last measurement. This is a hindcast: the weather of the day is taken as known. It becomes a forecast only when forecast weather replaces measured weather.

## C. Water temperature (T v3)

**Purpose.** Daily temperature of every river reach.

**Method.** LightGBM (feature set E16) on air temperature, snow, discharge where known, catchment descriptors, glacier melt proxy, hydropower and the Simstrat 1 m temperature of the outermost upstream lake, regularized and monotone in air temperature. A national version (v2n) drops discharge, hydropower and karst descriptors, which are not known everywhere, and is the one applied to ungauged reaches. A local calibration (seasonal harmonic regression of the residual, as for B) is used at stations.

**Result.** Root mean square error (RMSE) 1.52 deg C at unseen stations (median station 1.15), 0.83 deg C with local calibration. A random forest of the expected error shows no skill for temperature (rank correlation 0.15), so no temperature uncertainty is shown.

**Limits.** Statistical, no heat budget; the effect of removing a lake (`no_lakes.py`) is indicative only. Discharge and temperature are modeled separately.

## D. Lake water balance

**Purpose.** Lake level, inflow and (where it is not measured) outflow of every major lake.

**Method.** Volume balance: inflow = outflow + A dh/dt + (E - P) A, with measured level and outflow, rain from the grid, and evaporation from the Simstrat bulk formula (Livingstone and Imboden 1989) with the 1 m surface temperature of Simstrat and MeteoSwiss station data. Inflow is estimated as the sum of the gauged tributaries plus the model-A flow of the ungauged remainder. For lakes without a discharge gauge on the outflow, the outflow is reconstructed from the balance.

**Result.** Weekly NSE 0.92 on the inflow. Evaporation is uncertain by about 30 %.

## E. Mitigation replay and optimizer

**Purpose.** Answer "what if the outflow had been different" for a past event, and estimate the water to store (flood) or retain (drought).

**Method.** Model D is replayed with a modified outflow. The outflow follows the simulated level (slope dQ/dh of each lake, response time 3 to 60 days), is limited by capacity and by the rules of the BAFU fact sheets (Brienz curve, Lucerne residual and maximum outflow, lower levels, Murgenthal limit), and is routed downstream with fixed travel times. Murten, Neuchatel and Biel form one reservoir with one lever. An optimizer minimizes the exceedance volume over a window around the event.

**Limits.** Perfect knowledge of the future is assumed (hindsight analysis). The slope dQ/dh mixes hydraulics and operation. Full cantonal regulation rules are not yet included.

## F. LSTM (`lstm_benchmark.py`, `lstm_v2.py`)

**Purpose.** Test whether a neural network with memory beats model A.

**Method.** Long short-term memory network (PyTorch), one year of daily rain, air temperature, snow, evaporation and ice-melt inputs plus catchment descriptors, 128 cells, loss on the last 185 days of each 365-day window. Three networks with different settings (full descriptor set; 10 descriptors; a root-of-root target that weights low flows) are averaged. Settings were chosen on a split that leaves the test set aside (four spatial folds, trained 1999-2019, scored 2020-2023).

**Result.** NSE 0.69 alone, 0.71 when blended with A at 30 %; extremes not better; the gain is of the size of the sensitivity to the block choice (0.014). Not adopted.

## G. Hybrid physics model (`hybrid_aare.py`, `hybrid_aare_eval.py`)

**Purpose.** A model with conserved water, explicit states and a lake representation, whose behavior outside the observed range can be inspected.

**Structure.** Per catchment, nine altitude bands with snow (degree-day melt, seasonal melt factor), glacier ice (melts where the snow is gone; snow surviving to 1 October becomes glacier storage), a soil store with non-linear runoff generation and evaporation limited by soil moisture, a fast and a slow groundwater store, and a hydropower reservoir that stores part of the summer runoff and releases it in winter. Precipitation can increase with elevation, with the catchment mean preserved. A small neural network maps the 28 catchment descriptors to the 17 parameters (differentiable parameter learning), so that the parameters of an ungauged catchment are predicted, not calibrated. Lakes are solved by water balance with a fitted outflow rule (level, inflow, season; outflow never decreases with level or inflow).

**Training.** On 125 stations, with the Aare basin and the years 2003, 2011, 2015, 2018 and 2022 excluded, by gradient descent on the discharge (square-root scale), plus a term on the national mean annual glacier balance of the GLAMOS reference glaciers, for training catchments and training years only.

**Test.** Aare down to Thun (see `2026-12-21_hybrid_aare_test.md`, version 3): equal to A at the lumped outlet (NSE 0.83 against 0.82), below A at the smaller stations and through the lake chain; low flows overestimated; better than A on snow (correlation 0.97 to 0.99 against 0.4 for the degree-day input of A), on the response to rain (never less water with more rain) and on glacier balance (within 0.3 m w.e. of GLAMOS, after a declared calibration term).

**Limits.** Only tested on one basin; no water temperature yet (a heat budget is needed); glacier area is fixed; hydropower and diversions are crude.

## H. Variants for extremes (`q_v6_extremes.py`)

Weighting of extreme days, other transformations of discharge and larger trees on model A changed the median error on the annual maximum between 24.0 and 27.2 % (A: 25.3 %) and on low flows between 21.2 and 23.6 % (A: 22.2 %), on development data. No useful gain. Dropped.

## Using two model families together

A tree model and a hybrid model fail in different ways: the tree model is accurate where it has seen similar conditions and has no constraint elsewhere; the hybrid model respects mass and energy but carries structural errors (here: low flows, glacier melt). Running both is useful if each is given the role it suits:

| Role | Tree model (A, C) | Hybrid (G and a future temperature model) |
|---|---|---|
| Best estimate of the current state at gauged and ungauged reaches | yes | second opinion |
| Maps for the whole country, daily | yes (fast) | if the national run is affordable |
| Scenarios: no lakes, other regulation, a warmer or drier climate | no (indicative only) | yes |
| Uncertainty | spread of the folds | disagreement between the two families |
| Quality control | agreement with the hybrid | agreement with the tree model |

Disagreement above a threshold would be flagged on the map and could replace the present, weakly skilled uncertainty classes. A blend of the two (weights fixed on development data) is the third option, to be tested once the hybrid is final. The cost is two pipelines to maintain, version and test; an agreement test between them would become part of `src/tests`.
