#!/bin/bash
# Gap sweep on grids/sphere_block.inp: a unit sphere (material 1) above a
# block (material 2), screened kernel (kappa = 12), phi = 1 on both, unbounded
# exterior domain, collocation, adaptive gap refinement from dphi_dn.
#
# For each gap g the sphere is moved down by 0.02 - g (the grid has g = 0.02):
#   g<g>_full  gap refinement until no cell is marked (at most 10 cycles):
#              it does N cycles
#   g<g>_c<c>  the same, stopped after c = 0 .. N-1 cycles (the intermediate
#              meshes, which the driver does not write)
#   g<g>_ref   reference: ratio 1.5 instead of 3, minimum size 0.001
# Then errors.py computes the errors.
#
# Usage: ./run_all.sh              all gaps
#        ./run_all.sh 0.01 0.005   only these gaps
cd "$(dirname "$0")"
BEM=../build/bem_fma_3d
BASE=base_parameters_bem_3.prm
gaps=${@:-0.02 0.01 0.005 0.002}

make_case() {  # folder displacement cycles ratio minimum
  mkdir -p "$1"
  sed -e "s#^\(    set Displacements *= \).*#\1$2#" \
      -e "s#^\(    set Gap refinement cycles *= \).*#\1$3#" \
      -e "s#^\(    set Gap refinement ratio *= \).*#\1$4#" \
      -e "s#^\(    set Gap refinement minimum size = \).*#\1$5#" \
      $BASE > "$1/parameters_bem_3.prm"
}

run_case() {
  (cd "$1" && /usr/bin/time -f "%e" ../$BEM > log.txt 2> time.txt)
  echo "$1 exit $? wall $(tail -1 $1/time.txt) s cells $(grep 'tria of' $1/log.txt | tail -1 | awk '{print $6}')"
}

for g in $gaps; do
  d=$(python3 -c "print(round(0.02 - $g, 10))")
  make_case g${g}_full $d 10 3 0.002
  run_case g${g}_full
  # cycles that refined something: the ones with "N of M cells marked", N > 0
  n=$(grep 'cells marked' g${g}_full/log.txt | awk '$1 > 0' | wc -l)
  for ((c = 0; c < n; c++)); do
    make_case g${g}_c$c $d $c 3 0.002
    run_case g${g}_c$c
  done
  make_case g${g}_ref $d 12 1.5 0.001
  run_case g${g}_ref
done
python3 errors.py
