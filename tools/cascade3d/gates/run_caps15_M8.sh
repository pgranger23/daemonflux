#!/bin/zsh
# Shifted cap solves of G2.4(b) at M = 8 (GATES.md, entry of 2026-11-30, sections 2
# and 5, item 4): h_ref = 15 km, the 91 tables of c2/solver/sky15 (grid A widened to
# [-15, 15]^2: 5 deg in x, 2.5 deg in y), cap of 10 deg shifted by (dx, dy) deg
# (x east, y north; LocationGrid.cap_weights), everything else the frozen settings
# of RESULTS_C2.md (as gates/run_caps_M8.sh).
# Each boundary: 17 tangents (orders 0..8, cos and sin parts) in four processes of
# 5, 4, 4, 4 tangents, one process at a time on cores 0-3, each under
# /usr/bin/time -v.  Projected from cap10_A (3.37 core-h, 19.8 GB): about 3.4 core-h
# and 1 h 20 wall per boundary, about 20.9 core-h and 8 h wall for six.
# A process does not start with less than 28 GB available (stop, exit 3); outputs
# are never overwritten (run_solve3d.py refuses; an existing tangents file is
# skipped).  After the four processes of a boundary its own cells are combined at
# M = 8 (diagnostics; V_A is made afterwards by gates/shift_cells.py).
#
# Usage: zsh tools/cascade3d/gates/run_caps15_M8.sh [name ...]
#   names: s00 (0,0), s0p4 (0,+4), s0m4 (0,-4), sp40 (+4,0), sm40 (-4,0),
#   sp4p4 (+4,+4); also s0p2, s0m2, sp20, sm20, sm4m4, sm4p4, sp4m4, or NAME=dx,dy.
#   Default: the six of the gate, in this order.
# Frozen scheme of the boundary term: --e-moments 0 (since G2.9 level 1 is the
# setting of run_solve3d.py when nothing is said; added 2026-12-01, phase 1h).
source /home/pigrange/mc3d_work/runs/native3d/env.sh
OUT=$N3/c2/solver/caps15_M8
SKY15=$N3/c2/solver/sky15
G=$R/tools/cascade3d/gates
typeset -A SH
SH=(s00 0,0 s0p4 0,4 s0m4 0,-4 sp40 4,0 sm40 -4,0 sp4p4 4,4
    s0p2 0,2 s0m2 0,-2 sp20 2,0 sm20 -2,0 sm4m4 -4,-4 sm4p4 -4,4 sp4m4 4,-4)
BATCH=("0c,1c,1s,2c,2s" "3c,3s,4c,4s" "5c,5s,6c,6s" "7c,7s,8c,8s")
which=("$@")
(( ${#which} )) || which=(s00 s0p4 s0m4 sp40 sm40 sp4p4)
n_tab=$(ls $SKY15/sky_h15_x*.npz 2>/dev/null | grep -c 'npz$')
if [ $n_tab -ne 91 ]; then
  echo "expected 91 tables in $SKY15, found $n_tab: stop"; exit 4
fi
for w in $which; do
  if [[ $w == *=* ]]; then b=${w%%=*}; s=${w#*=}; else b=$w; s=${SH[$b]}; fi
  [ -n "$s" ] || { echo "unknown boundary $w: stop"; exit 2; }
  D=$OUT/$b
  mkdir -p $D
  gh=$D/git_head.txt
  [ -e $gh ] && gh=$D/git_head_$(date +%Y%m%d_%H%M%S).txt
  (cd $R && git rev-parse HEAD && git status --short tools/cascade3d) > $gh
  echo "shift $s" >> $gh
  for i in 1 2 3 4; do
    [ -e $D/tangents_b$i.npz ] && { echo "$b b$i exists, skipped"; continue; }
    avail=$(free -g | awk '/Mem:/{print $7}')
    echo "$b (shift $s) b$i start $(date +%T) available ${avail} GB" \
      "load $(cut -d' ' -f1-3 /proc/loadavg)"
    if [ $avail -lt 28 ]; then
      echo "$b b$i: less than 28 GB available, stop"; exit 3
    fi
    lg=$D/b$i.log; tm=$D/b$i.time
    if [ -e $lg ] || [ -e $tm ]; then
      st=$(date +%H%M%S); mv $lg $D/b${i}_failed_$st.log 2>/dev/null
      mv $tm $D/b${i}_failed_$st.time 2>/dev/null
    fi
    taskset -c 0-3 /usr/bin/time -v -o $tm $PY $G/run_solve3d.py run $D \
      --cap 10 --spacing 5,2.5 --half-width 15 --h-ref 15 --sky-dir $SKY15 \
      --shift=$s --M 8 --orders ${BATCH[$i]} --batch 5 --tag b$i --e-moments 0 \
      > $lg 2>&1
    rc=$?
    echo "$b b$i exit $rc $(date +%T)"
    grep -E "User time|System time|Maximum resident|Elapsed" $tm
    [ $rc -eq 0 ] || exit $rc
  done
  [ -e $D/cells_M8.npz ] || taskset -c 0-3 $PY $G/run_solve3d.py combine $D \
    --tags b1,b2,b3,b4 --M 8 --partial "" --out cells_M8.npz
done
