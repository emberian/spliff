#!/bin/bash
set -eu
ulimit -c 0
ldd verify
echo 'FIELDS shape mode trial decode replay tie AW JW integer total'
for k in 0 3 2 1; do
  for mode in A B; do
    date -u
    ./verify "$k" "$mode" 5
  done
done
for mode in A B; do
  date -u
  ./inner "$mode"
done
date -u
echo "CPU COMPLETE"
