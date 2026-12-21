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
| Experiments | `q_v6_extremes.py`, `lstm_benchmark.py`, `lstm_v2.py` (tuned LSTM ensemble), `hybrid_aare.py eval` (hybrid model on the Aare down to Thun; all need PyTorch), `national_wt_v3.py --no-lakes` then `no_lakes.py` | `data/Level2/q_v6`, `lstm`, `figures/no_lakes_*.png` |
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
- Forecasts: ICON-CH2-EPS (120 h) and the localized forecast (192 h) of MeteoSwiss are only available for the last 24 h of runs: they must be archived every day (`src/operational/archive_icon.py`).
- Pre-release actions are only considered within 7 days of the peak.
