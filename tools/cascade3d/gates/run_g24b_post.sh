#!/bin/zsh
# G2.4(b) after the six shifted solves (GATES.md, entry of 2026-11-30, sections 2, 4
# and 5 item 5, and its addition): no solve.
#   1. V_A (flat, the gate's) and V_A^rot (rotation of the local frame, reported)
#      by shift_cells.py from the six boundaries of caps15_M8/;
#   2. g2_4.py b (the gate, the band at lambda = 0.9, 1, 1.1, V_A^rot reported);
#   3. the five states of the second evaluation of G2.3 (g24b_states.py):
#      B + lam (V_A - A) at lam = 1, 0.9, 1.1; B + (V_A^rot - A); V_A as it is;
#      and their solver files (g2_3_file.py --cap10-cells; cap 5 = frozen cap5_B).
# Refuses unless the six directories each hold tangents_b1..b4.npz; never
# overwrites (every step refuses an existing output); stops at the first failing
# step (g2_4.py b: exit 1 with its result file written is the verdict FAIL, not a
# failure); prints the sha256 of every product.
#
# Usage: zsh tools/cascade3d/gates/run_g24b_post.sh
# Overrides (tests): CAPS15 (default $N3/c2/solver/caps15_M8), GOUT (default
# $N3/c2/solver/gates/G2.4b), CORES (default 0-3).
source /home/pigrange/mc3d_work/runs/native3d/env.sh
CAPS15=${CAPS15:-$N3/c2/solver/caps15_M8}
GOUT=${GOUT:-$N3/c2/solver/gates/G2.4b}
CORES=${CORES:-0-3}
C=$N3/c2/solver/caps_M8
G=$R/tools/cascade3d/gates
SIX=(s00 s0p4 s0m4 sp40 sm40 sp4p4)
for b in $SIX; do
  for i in 1 2 3 4; do
    [ -e $CAPS15/$b/tangents_b$i.npz ] || {
      echo "missing $CAPS15/$b/tangents_b$i.npz: stop"; exit 4; }
  done
done
SOLVES=${(j:,:)${SIX/#/$CAPS15/}}
VA=$CAPS15/V_A/cells_M8.npz
VR=$CAPS15/V_A_rot/cells_M8.npz
ST=$CAPS15/states
for p in $VA $VR $ST $GOUT/G2.4b.md $GOUT/G2.4b.json; do
  [ -e $p ] && { echo "$p exists: stop (never overwritten)"; exit 5; }
done
mkdir -p $CAPS15/V_A $CAPS15/V_A_rot $ST $GOUT
gh=$CAPS15/post_git_head.txt
[ -e $gh ] && gh=$CAPS15/post_git_head_$(date +%Y%m%d_%H%M%S).txt
(cd $R && git rev-parse HEAD && git status --short tools/cascade3d) > $gh
PRODUCTS=($gh)

step() {   # step NAME command...: run under taskset, stop on a non-zero exit
  local name=$1; shift
  echo "== $name $(date +%T)"
  taskset -c $CORES "$@"
  local rc=$?
  [ $rc -eq 0 ] || { echo "$name: exit $rc, stop"; exit $rc; }
}

step V_A $PY $G/shift_cells.py $VA --solves $SOLVES
PRODUCTS+=($VA)
step V_A_rot $PY $G/shift_cells.py $VR --solves $SOLVES --rotate
PRODUCTS+=($VR)

echo "== g2_4.py b $(date +%T)"
taskset -c $CORES $PY $G/g2_4.py b --cells-v $VA --cells-a $C/cap10_A/cells_M8.npz \
  --cells-b $C/cap10_B/cells_M8.npz --solve-a $C/cap10_A --cells-v-rot $VR \
  --outdir $GOUT
rc=$?
if [ $rc -eq 1 ] && [ -e $GOUT/G2.4b.json ]; then
  echo "g2_4.py b: verdict FAIL (exit 1), result written"
elif [ $rc -ne 0 ]; then
  echo "g2_4.py b: exit $rc, stop"; exit $rc
fi
PRODUCTS+=($GOUT/G2.4b.md $GOUT/G2.4b.json)

typeset -A XS LAMS
XS=(V_lam1 $VA V_lam0p9 $VA V_lam1p1 $VA Vrot_lam1 $VR)
LAMS=(V_lam1 1 V_lam0p9 0.9 V_lam1p1 1.1 Vrot_lam1 1)
for s in V_lam1 V_lam0p9 V_lam1p1 Vrot_lam1; do
  step state_$s $PY $G/g24b_states.py $ST/state_$s.npz --x ${XS[$s]} --lam ${LAMS[$s]}
  PRODUCTS+=($ST/state_$s.npz)
done
step state_V_A_as_is $PY $G/g24b_states.py $ST/state_V_A_as_is.npz --x $VA --as-is
PRODUCTS+=($ST/state_V_A_as_is.npz)
for s in V_lam1 V_lam0p9 V_lam1p1 Vrot_lam1 V_A_as_is; do
  step solver_$s $PY $G/g2_3_file.py --cap10 $C/cap10_B --cap5 $C/cap5_B \
    --cap10-cells $ST/state_$s.npz --out $ST/solver_g23_$s.npz
  PRODUCTS+=($ST/solver_g23_$s.npz)
done

echo "== products (sha256)"
sha256sum $PRODUCTS | tee $ST/products.sha256
echo "done $(date +%T)"
