#!/bin/bash
# Compares two ways of computing the collocation jump coefficient alpha for
# the screened kernel on the unit sphere test (kappa = 12, phi = 1):
#   laplace_r*  : Screened jump coefficient = laplace_row_sums
#   screened_r* : Screened jump coefficient = screened_function
# The cases are copies of ../convergence/collocation_r*; only that
# parameter changes. Then errors.py computes the errors of dphi/dn.
cd "$(dirname "$0")"
BEM=../../../build/bem_fma_3d
cases=${@:-laplace_r0 laplace_r1 laplace_r2 screened_r0 screened_r1 screened_r2 screened_r3}
for c in $cases; do
  (cd $c && /usr/bin/time -f "%e" $BEM > log.txt 2> time.txt)
  echo "$c exit $? wall $(tail -1 $c/time.txt) s"
done
python3 errors.py
