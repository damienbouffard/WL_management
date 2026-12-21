#!/bin/bash
# Download TabsD (daily mean air temperature, 1 km grid, MeteoSwiss) 2014-2025 into data/Level0. Existing files are skipped.
# Other daily grids available in the same STAC item (archive-ch): tmaxd_ch01r, tmind_ch01r, sreld_ch01r (relative sunshine duration).
set -u
R=https://data.geo.admin.ch/ch.meteoschweiz.ogd-surface-derived-grid/archive-ch
for y in $(seq 2014 2025); do
  f=ogd-surface-derived-grid-archive.tabsd_ch01r.swiss.lv95_${y}0101000000_${y}1231000000.nc
  d=data/Level0/meteoswiss_tabsd/$f
  [ -e "$d" ] && { echo "skip $y"; continue; }
  curl -s -f -m 900 -o "$d.part" "$R/$f" && mv "$d.part" "$d" && echo "ok TabsD $y"
done
echo finished
