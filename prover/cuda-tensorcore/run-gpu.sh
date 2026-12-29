#!/bin/bash
set -eu
ulimit -c 0
cuobjdump --dump-sass reference | grep -E "IMMA|BMMA|POPC" | awk '{for(i=1;i<=NF;i++)if($i~/^(IMMA|BMMA|POPC)/)print $i}' | sort | uniq -c
./reference small AB 5
for k in 0 1 2 3; do date -u; ./reference "$k" AB 7; done
date -u
