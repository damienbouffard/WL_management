# WL_management

Lake and river hydrology of Switzerland for flood and drought management: water balance of the lakes, regional rain-runoff model for
ungauged rivers, lake evaporation, river temperature, and the water volumes to store (or release in advance) against floods and droughts.
Demonstration prototype; see `CLAUDE.md` for aims and rules, `LOG.md` for the history, `documents/2026-12-21_workflow_overview_en.pdf` (and `_fr.pdf`, built by `src/workflow_pdf.py`) for the one-page workflow.

## Pipeline (run from the project root, in this order)

| Step | Script | Output |
|---|---|---|
| 1. Raw data | `src/download_bafu.py`, `download_bafu_all_q.py`, `download_bafu_extend.py`, `download_meteo_catchments.sh`, `download_tabsd.sh`, `download_meteo_extend.sh`, `download_meteo_2026.py` (monthly 2026 grids), `download_simstrat.py` | `data/Level0/...` (never edited) |
| 2. Catchments | `build_catchments.py UNZIPPED_BAFU_DIR`, `build_ezg_all.py UNZIPPED_BAFU_DIR`, `build_station_static.py CAMELS_DIR` | `data/Level1/catchments`, `station_static.csv` |
| 3. Forcing | `catchment_rain.py`, `catchment_temp.py` (stations); `national_forcing.py` (all catchments >= 5 km2) | `data/Level2/catchment_*.csv`, `data/Level2/national/` |
| 4. Regional model | `build_regional_table.py`, `regional_model_v3.py`, (v3); `q_v4_table.py`, `q_v4_experiments.py`, `q_v4_calibrate.py`; superseded scripts are in `src/obsolete/` | `data/Level2/q_v4/` |
| 5. Lakes | `lake_evaporation.py`, `lake_balance_all.py`, `lake_operations.py`, `lake_outflow_policy.py`, `lake_table.py` | `lake_balance_daily.csv`, `lake_regulation_table.csv` |
| 6c. Descriptors v5 | `hydropower_features.py` (BFE WASTA + dams), `glacier_features.py` (GLAMOS SGI2016), `calendar_features.py` (weekend, holidays) | `data/Level1/catchments/{hydropower,glacier}_features.csv` |
| 4b. Regional model v5 | `regional_model_v5.py`, `national_predict_v5.py` (V8 features + calendar terms in stage 2) | `q_v5/`, `models/regional_v5.txt`, `national/q_sim_v5.npy` |
| 6d. Temperature v3 | `river_temperature_v3.py` (E16), `national_wt_v3.py` (E15, every catchment) | `wt_v3/`, `models/river_temp_v3*.txt`, `national/wt_v3n.npy` |
| 6b. Rivers, all catchments | `national_wt_v2.py`, `dashboard/build_rivers.py` | `national/wt_v2n.npy`, `dashboard_v2/rivers.json` |
| 6. Rivers | `station_lake_links.py`, `wt_v2_table.py`, `wt_v2_experiments.py`, `river_temperature_v2.py`, `wt_v2_calibrate.py` (v1: `river_temperature.py`) | `data/Level2/wt_v2/`, `models/river_temp_v2.txt` |
| 7. Storage | `storage_needs.py` | `storage_flood_by_lake_year.csv`, `storage_drought_by_lake_year.csv` |
| 7c. Catchment audit | `audit_catchments.py CAMELS_TOPO_CSV` | `data/Level2/catchment_audit/` |
| 7b. Dashboard | `download_return_periods.py`, `dashboard/build_dashboard_data.py`, `dashboard/index.html` | `data/Level2/dashboard_v2/`, artifact `960aea07-...` |
| 8a. Uncertainty | `reach_uncertainty.py` (before `dashboard/build_rivers.py`) | `national/uncertainty.csv` |
| Experiments | `q_v6_extremes.py`, `lstm_benchmark.py`, `lstm_v2.py` (tuned LSTM ensemble), `hybrid_aare.py eval` (hybrid model on the Aare down to Thun), `hybrid_basins.py train|eval reuss|rhone [_lq]` (same test on the Reuss to Lucerne and the Rhone to Lake Geneva; `hybrid_lgb_coupling.py aare|reuss|rhone` (second-stage LightGBM on hybrid states), `catchment_prelim.py` (preliminary daily MeteoSwiss grids for the days after the last monthly file), `forecast_chain.py` (discharge forecast from the archived ICON ensemble), `forecast_lakes.py` (level forecast of Lakes Lucerne and Geneva from it), `archive_icon.py` (daily ICON-CH2-EPS archive reduced to station catchments; needs eccodes), `hydropower_learning.py [transfer]` (learned operation on the Rhone gauges, needs the Rhone hybrid run first) all need PyTorch), `national_wt_v3.py --no-lakes` then `no_lakes.py` | `data/Level2/q_v6`, `lstm`, `figures/no_lakes_*.png` |
| 8. Documents | `workflow_pdf.py`, `report_pdf.py` (23-page AI-generated report; figures by `report_figures.py`) | `documents/` |

Shared modules: `water_balance.py` (reading BAFU series, net inflow), `regional_features.py` (features and snow model), `morphology.py` (Datalakes area vs depth), `bafu_api.py`.

## Tests
`python src/tests/test_pipeline.py` (or `python -m pytest src/tests -q`): physical bounds of the products (evaporation, discharge, temperature), the lake balance identity, ordered alert thresholds, skill floors (regional model, lake inflow, river temperature), storage tables, and a scan that no script writes into `data/Level0` except the download scripts (new files only). Run after every pipeline change.

## Environment
`environment.yml` lists the dependencies (Python 3, numpy, pandas, scipy, xarray, netCDF4, geopandas, shapely, pyogrio, lightgbm, scikit-learn, matplotlib, pypdf).
The BAFU catchment archive (841 MB, `data/Level0/bafu_catchments`) must be unzipped into a scratch folder before steps 2.

## Data sources
BAFU hydrological data (data.bafu.admin.ch, hydrodaten.admin.ch), BAFU topographic catchments and danger thresholds, MeteoSwiss RhiresD, TabsD and station data
(data.geo.admin.ch), Datalakes lake morphology (Eawag), Simstrat on Alplakes (Eawag), CAMELS-CH (Zenodo 10.5281/zenodo.15025258), BAFU lake-regulation fact sheets (2020).

## Operational use (foundations)
- Forecasts: ICON-CH2-EPS (120 h) and the localized forecast (192 h) of MeteoSwiss are only available for the last 24 h of runs: they must be archived every day with `src/archive_icon.py` (reduces each run to the station catchments, resumes broken downloads; first archived run 23 December 2026). `src/national_forecast.py` gives the natural discharge of all 9129 catchments for 5 days (21 members; run by `src/run_daily.py`). The older raw-GRIB archiver (11 MB per variable and step) is superseded and moved to `obsolete/archive_icon_raw_grib.py`.
- Pre-release actions are only considered within 7 days of the peak.

## Added 2026-12-24
- `src/flood_alerts.py` (peak-corrected columns and warning/watch levels, called by `forecast_chain.py`), `src/extremes_correction.py` (tail ratio), `src/flood_classifier.py` (rain-and-model classifier, tested, not used), `src/hybrid_synthesis.py`, `src/hybrid_blend.py` (hybrid and tree-model blend, not adopted).
- `src/national_postprocess.py` (station-calibrated national forecast and map, run by `run_daily.py`), `src/lake_sheets.py` (`documents/lake_sheets.pdf`), `src/framework_figures.py` (schematics), `src/dashboard/build_forecast.py` (dataset `wl_forecast`; upload `data/Level2/dashboard_v2/forecast.json` by hand after the daily run).
- `src/dashboard/index.html` is now the live page of 2026-12-24 (the previous file is in `src/obsolete/`).
- `src/lake_operation_learning.py` (learned level change per lake; models in `data/Level2/forecast/lake_learning_models/`, used by `forecast_lakes.py`), `src/q_v6_search.py` (regional v6 search, not adopted).
- `src/hybrid_national.py`, `src/hybrid_national_maps.py`, `src/hybrid_national_summary.py`: national hybrid scenario runs and the leave-block-out test.
- 2026-12-24: dashboard card #card-scen (national hybrid scenarios, image asset) added; page version 32.
- `src/lake_limits_compliance.py`: record against the limits read in the regulation documents (`data/Level1/regulation/lake_limits_2026-12-24.csv`; sources in `documents/2026-12-24_lake_regulation_sources.md`).
- `src/leman_rule.py`: Geneva regulation as an outflow rule, compared with persistence and the learned model.
- `src/zurich_rule.py`: outflow by date and level fitted on the record (substitute for the 1977 chart), compared with persistence and the learned model.
- `src/lake_inflows.py`: inflows of every lake (>= 1 km2) from the BAFU outlet points, with river names, measured discharge and temperature, duplicate checks (`data/Level2/lake_inflows/`).
- `src/lake_inflows_review.py`: systematic review of the inflows larger than 30 km2 (stations, modeled runoff, lakes inside, lake type).
- `src/lake_inflows_maps.py`: maps `figures/lake_inflows_review_01..08.png`.
- `src/drought_bias_test.py`, `src/drought_memory_test.py`: why the regional model overestimates low flows in dry years (year-blind protocol, long-memory features); results in `data/Level2/q_v6/`.
- `src/calibration_drought_validation.py`: calibration fitted before the test year, scored in dry and normal years (low-flow bias, deficit below Q347); outputs in `data/Level2/q_v6/`, `figures/calibration_temporal.png`.
- `src/lowflow_correction.py`: test of a low-flow correction factor from catchment descriptors at stations left out (no skill); `figures/lowflow_correction.png`.
- `src/lake_inflow_deficit.py`: deficit below Q347 of the gauged inflows of each natural lake (lower bound, no model); `figures/lake_inflow_deficit.png`.
- `src/report_figures_review.py`: framework figure and lake-balance figure redrawn after review 1 of the report.
- `src/assimilation_spacing_test.py`: skill of the last-measurement correction for measurements every 1 to 14 days.
- `src/catchment_outlets.py`: outlet coordinates (LV95 and WGS84) of the 9,129 catchments, i.e. where the national models predict Q and T.
- `src/catchment_series_figure.py`: discharge and temperature figure and csv of one catchment from the national models (`python src/catchment_series_figure.py EZGNR "Name"`).
- `src/report_tex.py`: LaTeX version of the report (`documents/latex/report.tex`); needs TeX Live (pdflatex, latexmk, packages tcolorbox, enumitem, titlesec, caption, longtable, float, microtype).
- `src/download_vhv.py`: validated daily Q and T of the cantonal stations of the Veille Hydrologique Vaud (https://www.vhv.ch) into `data/Level0/vhv_vaud/`.
- `src/vhv_stations_eval.py`: matching of these stations to BAFU catchments and blind test of models A and C.

- `src/download_ag.py`, `src/ag_import.py`: Q and T (10 min, then daily) of the Aargau-service stations (AG, ZH, LU, BE) into `data/Level0/ag_hydrometrie/` and `data/Level2/ag_hydrometrie/`. `src/ag_stations_eval.py` (matching and blind test), `src/ag_training_table.py`, `src/ag_retrain.py`, `src/ag_retrain_wt.py` (retraining with spatial blocks), `src/national_predict_ag.py` and `national_wt_v3.py --ag` (national runs v7 / v5n), `src/lake_balance_hallwilersee.py`, `src/ag_residual_flows.py`.
- `src/national_predict_vhv.py`, `src/lake_drought_volume.py`, `src/forecast_skill_by_lead.py`: national run with the Vaud-trained model A, drought volume terms per lake, forecast skill by lead time.
