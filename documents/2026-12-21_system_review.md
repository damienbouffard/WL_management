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
| [Bogner et al., HESS 2025](https://hess.copernicus.org/articles/29/1685/2025/) | Switzerland, 54 temperature stations, forecasting, unseen stations | RMSE 1.15 deg C (1 day) to 1.47 deg C (32 days) |
| [Rahmani et al. 2021](https://pubs.usgs.gov/publication/70238318) | USA, temperature, unmonitored basins, LSTM | RMSE 1.13 deg C |

## 3. Assessment

Discharge in ungauged basins is in the range of published work, probably slightly below the best LSTM models. Water temperature at unseen stations is comparable (median station 1.15 deg C) but weaker when all reaches are considered (pooled RMSE 1.66 deg C). No LSTM benchmark has been run on our own data.

## 4. Weaknesses, in order of importance

1. **Mitigation tool.** Three errors were corrected on 21 December 2026: lake outflow now follows the simulated level; Walensee (not regulated) is no longer a lever; Murten, Neuchatel and Biel are treated as one reservoir regulated at Port. Remaining: the level-outflow slope is a regression that mixes hydraulics and operation, and perfect forecast and fixed travel times are assumed.
2. **Extremes.** On the test set, the median absolute error of the mean annual maximum is about 31 % and that of the low-flow quantile about 29 % (regional model). These matter more than NSE for floods and droughts.
3. **No forecasts.** The forcing ends on 30 November 2026. The gridded rain product used here is not available in real time; scores with ICON or radar rain will be lower.
4. **Validation.** The test set has now been evaluated for several model versions, so later values are slightly optimistic. 33 of 173 river stations (strongly regulated) are excluded from the discharge scores.
5. **Software.** The project has no version control (a faulty edit deleted two charts without a way back), several parallel model versions, no tests inside the project, and the page has not been tested in a real browser.

## 5. Proposed order of work

1. Calibrate the level-outflow relation on the regulation rules of each lake.
2. Put the project under git and move the page tests into `src/`.
3. Build the forecast chain (ICON, real-time rain) and verify it on past forecasts.
4. Run an LSTM benchmark with the same protocol.
