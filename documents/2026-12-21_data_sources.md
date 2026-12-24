# Data sources (state of 21 December 2026)

The `data/` folder (about 16 GB) is not under git. This page records where each raw dataset in `data/Level0` comes from and how to retrieve it. Files in `data/Level0` are never edited or overwritten.

STAC items below means `https://data.geo.admin.ch/api/stac/v1/collections/<collection>/items`; the download link of each file is listed there.

## 1. Retrieved by script

Run from the project root, after creating the target folders.

| Folder in `data/Level0` | Content | Source | Script |
|---|---|---|---|
| `bafu/daily/` | daily discharge and level | BAFU API, `https://data.bafu.admin.ch/api` | `python src/download_bafu.py data/Level0/bafu/daily` (lake stations, from 1970), then `python src/download_bafu_all_q.py` (all discharge stations, from 2014) |
| `bafu/daily_pre2014/` | discharge and level, 1999-2013 | BAFU API | `python src/download_bafu_extend.py pre2014` |
| `bafu/daily_wt/` | water temperature, from 1999 | BAFU API | `python src/download_bafu_extend.py wt` |
| `meteoswiss_rhiresd/`, `meteoswiss_tabsd/` | daily 1 km precipitation and air temperature | STAC collection `ch.meteoschweiz.ogd-surface-derived-grid` | `bash src/download_meteo_catchments.sh` (precipitation 2014-2025), `bash src/download_tabsd.sh` (temperature 2014-2025), `bash src/download_meteo_extend.sh` (1999-2013), `python src/download_meteo_2026.py` (current year) |
| `bafu_catchments/` | catchment subdivision of Switzerland | STAC collection `ch.bafu.wasser-einzugsgebietsgliederung` | `bash src/download_meteo_catchments.sh` |
| `bafu_stats/pdf_hq/`, `pdf_nq/` | flood and low-flow statistics per station (PDF) | `https://www.hydrodaten.admin.ch/documents` | `python src/download_return_periods.py UNZIPPED_HQ_DIR UNZIPPED_NQ_DIR` (needs the two shapefiles of section 2) |
| `simstrat/` | simulated lake temperature at 1 m depth | Alplakes API (Eawag), `https://alplakes-api.eawag.ch` | `python src/download_simstrat.py` |
| `icon_ch2_eps/` | ICON-CH2-EPS forecasts, 21 members, reduced to the mean over each station catchment (one `.npz` per run, from 23 December 2026; raw GRIB files are not kept) | STAC collection `ch.meteoschweiz.ogd-forecasting-icon-ch2`; only the last 24 h are online | `python src/archive_icon.py` once a day (see the script header) |

## 2. Retrieved by hand

| File or folder in `data/Level0` | Content | Source |
|---|---|---|
| `bafu/hydro_sensor_pq.geojson` | BAFU station list (needed before `download_bafu_all_q.py`) | <https://www.hydrodaten.admin.ch/web-hydro-maps/hydro_sensor_pq.geojson> |
| `bafu/regulation/` | 8 lake-regulation fact sheets (PDF) | <https://www.bafu.admin.ch/fr/regulations-importantes> |
| `bafu_stats/*.zip` | Q347, mean discharge, flood and low-flow statistics, temperature stations | STAC collections `ch.bafu.hydrologie-q347`, `ch.bafu.mittlere-abfluesse`, `ch.bafu.hydrologie-hochwasserstatistik`, `ch.bafu.hydrologie-niedrigwasserstatistik`, `ch.bafu.hydrologie-wassertemperaturmessstationen` |
| `bfe_hydropower/` | hydropower plants and supervised dams (GeoPackage) | STAC collections `ch.bfe.statistik-wasserkraftanlagen`, `ch.bfe.stauanlagen-bundesaufsicht` |
| `bfe_hydro_energy/ogd17_fuellungsgrad_speicherseen.csv` | weekly energy content of the storage lakes (GWh) for Valais, Graubuenden, Ticino, rest of Switzerland and total, Sunday 24:00 (dated Monday), 2000-01-03 to 2026-12-21 | `https://www.bfe-ogd.ch/ogd17/ogd17_fuellungsgrad_speicherseen.csv` (BFE, open data, attribution required) |
| `bfe_hydro_energy/ogd104_stromproduktion_swissgrid.csv` | daily production by type (run-of-river, storage, nuclear, thermal, PV, wind) in GWh from 2015; storage values end on 22 December 2026, run-of-river values run on to 3 January 2027 (model values, to be checked); part of the daily values is modeled | `https://www.bfe-ogd.ch/ogd104_stromproduktion_swissgrid.csv` (BFE, energiedashboard.ch). Downloads need a browser-like User-Agent header. |
| `envidat_swiss_elec/` | `hydropower.zip` (unzipped in `hydropower/`): 69 plants (turbine and pump flow and power, reservoir links), 68 reservoirs (volume, altitude, coordinates, names), hourly natural inflow 2009-2019 (units stated as m3/s, but values of 10^3 to 10^4 suggest another unit: to check before use); `swissgrid_data.zip` (grid nodes, not used); `readme.txt`. CC-BY 4.0, EPFL | EnviDat dataset swiss-elec, `https://www.envidat.ch/dataset/swiss-elec` (files at `zhw-b.s3.cloud.switch.ch`) |
| `swisstopo/` | swissBOUNDARIES3D, January 2026 | STAC collection `ch.swisstopo.swissboundaries3d`, item `swissboundaries3d_2026-01` |
| `meteoswiss_smn/` | daily station data | STAC collection `ch.meteoschweiz.ogd-smn`, files `ogd-smn_<station>_d_historical.csv` and `_recent.csv`; stored here without the `ogd-smn_` prefix (copied from the `WaterLevel` project) |
| `camels_ch/` | CAMELS-CH, version 0.9 | Zenodo, <https://doi.org/10.5281/zenodo.15025258> |
| `glamos/` | Swiss Glacier Inventory 2016 (unzipped into `sgi2016/`) | <https://doi.glamos.ch/data/inventory/inventory_sgi2016_r2020.zip> |
| `datalakes/` | lake area against depth (36 CSV files) | <https://www.datalakes-eawag.ch/lakemorphology> |

## 3. Hand-made input outside `data/Level0`

`data/Level1/lakes_bafu_stations.csv` (lakes with their level and outflow stations) was written by hand. No script recreates it, several scripts depend on it, and it is **not under git**. It should be backed up.

## 4. Limits of reproducibility

- A new download will not be identical: BAFU data still marked as provisional are revised, the current-year and `recent` files change, and Simstrat runs are recomputed.
- The download scripts skip existing files. They do not update a series that is already there.
- The full chain has not been rerun from an empty `data/` folder.
- Terms of use and required citations of each provider have to be checked before results are redistributed.
