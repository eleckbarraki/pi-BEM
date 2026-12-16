#!/bin/bash
# Test A: a unit sphere alone, screened kernel (kappa = 12), phi = 1.
# Runs every case of this folder (collocation_r*, galerkin_r*: r = number of
# global refinements), then computes the errors and draws the plots.
# Usage: ./run_all.sh            all cases
#        ./run_all.sh galerkin_r1 collocation_r0   only these
cd "$(dirname "$0")"
BEM=../../build/bem_fma_3d
cases=${@:-$(ls -d collocation_r* galerkin_r*)}
for c in $cases; do
  (cd $c && /usr/bin/time -f "%e" ../$BEM > log.txt 2> time.txt)
  echo "$c exit $? wall $(tail -1 $c/time.txt) s"
done
python3 errors.py
