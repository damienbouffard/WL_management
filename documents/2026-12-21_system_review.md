# System review and comparison with published models (21 December 2026)

Literature values come from web search summaries. The two key HESS articles could not be opened (HTTP 403), so these values should be checked in the original papers before citation. Catchments, periods, forcing and test designs differ between studies; the comparison gives orders of magnitude, not a ranking.

## 1. Simple baselines on our test set (2024 to 2026)

| Discharge, median NSE, 140 stations | Value |
|---|---|
| Day-of-year climatology | 0.07 |
| Persistence, 1 / 3 / 7 days | 0.72 / 0.38 / 0.14 |
| Regional model (station not used in training) | 0.70 |
| Local calibration | 0.81 |
| Calibration and last measurement (1 day old) | 0.86 |

| Water temperature, median station RMSE (deg C), 67 stations | Value |
|---|---|
| Day-of-year climatology | 1.79 |
| Persistence, 1 / 7 days | 0.62 / 1.51 |
| Regional model | 1.15 |
| Local calibration | 0.79 |

## 2. Published values

| Study | Setting | Result |
|---|---|---|
| [CH-RUN, HESS 2025](https://hess.copernicus.org/articles/29/1061/2025/) | Switzerland, LSTM and PREVAH, reconstruction | median NSE 0.76 (LSTM), 0.72 (PREVAH) |
| [Kratzert et al. 2019](https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2019WR026065) | USA, 531 basins, ungauged test | median NSE 0.69 (LSTM), 0.64 (calibrated SAC-SMA), 0.58 (National Water Model) |
| [Viviroli et al. 2009](https://www.sciencedirect.com/science/article/abs/pii/S0022169409005174) | Switzerland, calibrated PREVAH | median NSE 0.75 (calibration), 0.72 (validation) |
| [Padrón et al., HESS 2025](https://hess.copernicus.org/articles/29/1685/2025/) | Switzerland, 54 temperature stations, forecasting, unseen stations | RMSE 1.15 deg C (1 day) to 1.47 deg C (32 days) |
| [Rahmani et al. 2021](https://pubs.usgs.gov/publication/70238318) | USA, temperature, unmonitored basins, LSTM | RMSE 1.13 deg C |

## 3. Assessment

Discharge in ungauged basins is in the range of published work, probably slightly below the best LSTM models. Water temperature at unseen stations is comparable (median station 1.15 deg C) but weaker when all reaches are considered (pooled RMSE 1.66 deg C). A first LSTM benchmark on our own data is reported in section 4.

## 4. Experiments of 21 December 2026

**LSTM benchmark** (`src/lstm_benchmark.py`, same stations and test protocol; one network per block, 64 cells, rain, air temperature and static descriptors, 20 epochs, one seed, barely tuned):

| Test 2024-2026, 140 stations | LightGBM | LSTM | Average of both |
|---|---|---|---|
| Median NSE | 0.70 | 0.60 | 0.67 |
| Median NSE on log discharge | 0.75 | 0.62 | 0.72 |
| Error on mean annual maximum | 31 % | 30 % | 29 % |
| Error on low-flow quantile | 29 % | 39 % | 37 % |

This first LSTM did not beat the current model.

**LSTM tuning** (`src/lstm_v2.py`). Nine settings were compared without using the test set: 4 spatial folds, training on 1999-2019, scores on 2020-2023 at the held-out stations. On this split the first LSTM reached a median NSE of 0.57 (LightGBM 0.72). Adding the snow and evaporation inputs of the regional model helped most (0.64), and averaging three networks helped further (0.68). The three settings (128 cells; same with 10 static descriptors; same with a target that gives more weight to low flows) and an LSTM share of 30 % in the blend with LightGBM were fixed on this split, then run once on the test set (second LSTM evaluation on the test set).

| Test 2024-2026, 140 stations | LightGBM | LSTM, 3 networks | Blend (30 % LSTM) |
|---|---|---|---|
| Median NSE | 0.68 | 0.69 | 0.71 |
| Median NSE on log discharge | 0.75 | 0.74 | 0.76 |
| Error on mean annual maximum | 29 % | 29 % | 31 % |
| Error on low-flow quantile | 25 % | 30 % | 27 % |

The blend improves the median NSE at 100 of 140 stations. It does not improve the extremes. LightGBM scores 0.68 here and 0.70 in the table above because the station blocks differ slightly (order of the stations in the clustering); against the 0.70 predictions the blend reaches 0.71. The gain is therefore of the same order as the sensitivity to the choice of blocks, and the production model is unchanged.

**Extremes** (`src/q_v6_extremes.py`, development data 1999-2023). Weighting of extreme days, other transformations of discharge and larger trees changed the median error on the annual maximum between 24.0 and 27.2 % (current model 25.3 %) and on low flows between 21.2 and 23.6 % (current 22.2 %). No useful gain; the next candidates are better forcing (hourly or radar rain, snow data).

**Rivers without lakes** (`src/no_lakes.py`, figures `figures/no_lakes_*.png`). Discharge reconstructed from measured lake storage changes, 1999-2025, six stations: mean annual maximum +28 to +49 %, annual 7-day low flow -8 to -27 %. Water temperature, statistical counterfactual only: median -3.6 deg C in summer and -0.6 deg C in winter below lakes.

## 5. Weaknesses, in order of importance

1. **Mitigation tool.** The replay now follows the simulated level and applies rules from the BAFU fact sheets (Brienz capacity curve, Lucerne residual and maximum outflow, lower levels, Murgenthal limit; Zug and Walensee are not levers). The level-outflow slope of the other lakes still mixes hydraulics and operation; the full regulation rules are not in the fact sheets. Perfect forecast and fixed travel times are assumed.
2. **Extremes.** On the test set, the median absolute error of the mean annual maximum is about 31 % and that of the low-flow quantile about 29 % (regional model).
3. **No forecasts.** The forcing ends on 30 November 2026. The gridded rain product used here is not available in real time.
4. **Validation.** The test set has been evaluated for several model versions, so later values are slightly optimistic. 33 of 173 river stations (strongly regulated) are excluded from the discharge scores.
5. **Software.** `src/tests` covers the data products (10 tests), but not the dashboard page, which has not been tested in a real browser.

## 6. Proposed order of work

1. Obtain the complete regulation rules (cantons) for the lakes used as levers.
2. Archive ICON forecasts, then build and verify the forecast chain.
3. If the LSTM is pursued: more seeds, hourly or radar rain, and pre-training on a larger set of basins (e.g., CAMELS-CH and neighboring countries).
