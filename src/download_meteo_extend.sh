#!/bin/bash
# Extend RhiresD and TabsD (MeteoSwiss, daily 1 km) back to 1999 for more floods and droughts in training (2003 drought, 1999 and 2005 floods).
# Existing files are skipped. Run from the project root.
set -u
R=https://data.geo.admin.ch/ch.meteoschweiz.ogd-surface-derived-grid/archive-ch
for y in $(seq 1999 2013); do
  for v in rhiresd tabsd; do
    g=ch01h; [ $v = tabsd ] && g=ch01r
    f=ogd-surface-derived-grid-archive.${v}_${g}.swiss.lv95_${y}0101000000_${y}1231000000.nc
    d=data/Level0/meteoswiss_${v}/$f
    [ -e "$d" ] && { echo "skip $v $y"; continue; }
    curl -s -f -m 1200 -o "$d.part" "$R/$f" && mv "$d.part" "$d" && echo "ok $v $y" || echo "FAIL $v $y"
  done
done
echo finished
