#!/bin/bash
# The reduced Kelvin contact case with the iterated linearisation (the
# corner of the box, kappa = 5, as RUN_SCA/final/edge_k5 but with a coarser
# obstacle and body, one indentation and eight iterations, the obstacle
# BEM by the Galerkin FMM), for checking
# that a change keeps the results and for timing it.
#
#   benchmarks/contact_regression/run.sh <label> [build directory]
#
# runs in RUN_SCA/regression/<label> (one process: the iteration needs it)
# and writes the log to run.log there. Compare two runs with compare.py.
# THREADS sets the threads (8 by default), PRM another parameter file.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
label=${1:?usage: run.sh <label> [build directory]}
build=$(cd "${2:-$root/build_sca}" && pwd)
# At most 8 threads (and BLAS threads), whatever the machine.
threads=${THREADS:-8}
run="$root/RUN_SCA/regression/$label"
mkdir -p "$run"
cp "${PRM:-$here/parameters_bem_3.prm}" "$run/parameters_bem_3.prm"
cd "$run"
start=$(date +%s)
"$build/bem_fma_3d" "$threads" > run.log 2>&1
echo "$label ($threads threads): $(( $(date +%s) - start )) s, $run"
