#!/bin/bash
# Download RhiresD (daily 1 km precipitation, MeteoSwiss) 2014-2025 and the BAFU topographic catchments into data/Level0.
# Existing files are skipped (Level0 is never overwritten). Run from the project root.
set -u
R=https://data.geo.admin.ch/ch.meteoschweiz.ogd-surface-derived-grid/archive-ch
for y in $(seq 2014 2025); do
  f=ogd-surface-derived-grid-archive.rhiresd_ch01h.swiss.lv95_${y}0101000000_${y}1231000000.nc
  d=data/Level0/meteoswiss_rhiresd/$f
  [ -e "$d" ] && { echo "skip $y"; continue; }
  curl -s -f -m 900 -o "$d.part" "$R/$f" && mv "$d.part" "$d" && echo "ok RhiresD $y"
done
f=wasser-einzugsgebietsgliederung_2056.gpkg.zip
d=data/Level0/bafu_catchments/$f
[ -e "$d" ] || { curl -s -f -m 1800 -o "$d.part" "https://data.geo.admin.ch/ch.bafu.wasser-einzugsgebietsgliederung/wasser-einzugsgebietsgliederung/$f" && mv "$d.part" "$d" && echo "ok catchments"; }
echo finished
