#!/bin/bash
set -eu
ulimit -c 0
for k in 0 1 2 3; do date -u; ./prover "$k" AB 7 compare; done
date -u
