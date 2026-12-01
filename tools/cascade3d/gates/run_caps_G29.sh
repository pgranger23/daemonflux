#!/bin/zsh
# G2.9 (stage A): the two cap solves of the variation of
# $N3/c2/solver/stageA/G2.9_variation.md, then the gate.  NOT RUN in phase 1.
#   esub4   level 1: 4 sub-bins per energy bin  (run_solve3d.py --e-sub 4)
#   esub16  level 2: 16 sub-bins per energy bin (run_solve3d.py --e-sub 16)
# Configuration of caps_M8/cap10_B (level 0, frozen): cap of 10 deg, grid B (5 x 1.25),
# h_ref 0, the sky/ tables, M = 8, guard of G2.7; Phi_0 alike (the primal of each
# level takes its own no-cutoff boundary).  Each boundary: 17 tangents in four
# processes of 5, 4, 4, 4, one process at a time on cores 0-3 under /usr/bin/time -v
# (cap10_B: 3.4 core-h, 18.8 GB peak for 5 tangents).  A process does not start with
# less than 28 GB available; outputs are never overwritten (run_solve3d.py refuses).
# Stop rule of the gate: after b1 of each level, phi_0 of that level is compared with
# level 0; the driver stops (exit 4) if it moves a cell by more than 0.5% unless
# PHI0_OK=1 is set (the manager's answer to the report).
#
# Usage: zsh tools/cascade3d/gates/run_caps_G29.sh [esub4 esub16]
source /home/pigrange/mc3d_work/runs/native3d/env.sh
OUT=$N3/c2/solver/caps_G29
G=$R/tools/cascade3d/gates
typeset -A ES
ES=(esub4 4 esub16 16)
BATCH=("0c,1c,1s,2c,2s" "3c,3s,4c,4s" "5c,5s,6c,6s" "7c,7s,8c,8s")
which=("$@")
(( ${#which} )) || which=(esub4 esub16)
for b in $which; do
  [[ -n ${ES[$b]} ]] || { echo "unknown level $b"; exit 2; }
  D=$OUT/$b
  mkdir -p $D
  (cd $R && git rev-parse HEAD && git status --short tools/cascade3d) > $D/git_head_$(date +%Y%m%d_%H%M%S).txt
  for i in 1 2 3 4; do
    [ -e $D/tangents_b$i.npz ] && { echo "$b b$i exists, skipped"; continue; }
    avail=$(free -g | awk '/Mem:/{print $7}')
    echo "$b b$i start $(date +%T) available ${avail} GB load $(cut -d' ' -f1-3 /proc/loadavg)"
    if [ $avail -lt 28 ]; then
      echo "$b b$i: less than 28 GB available, stop"; exit 3
    fi
    [ -e $D/b$i.log ] && mv $D/b$i.log $D/b$i.log.$(date +%s)
    taskset -c 0-3 /usr/bin/time -v -o $D/b$i.time $PY $G/run_solve3d.py run $D \
      --cap 10 --spacing 5,1.25 --M 8 --orders ${BATCH[$i]} --batch 5 --tag b$i \
      --e-sub ${ES[$b]} > $D/b$i.log 2>&1
    rc=$?
    echo "$b b$i exit $rc $(date +%T)"
    grep -E "User time|System time|Maximum resident|Elapsed" $D/b$i.time
    [ $rc -eq 0 ] || exit $rc
    if [ $i -eq 1 ] && [ "${PHI0_OK:-0}" != 1 ]; then
      $PY - $D/tangents_b1.npz <<'PYEOF' || exit 4
import sys
import numpy as np
sys.path.insert(0, "/afs/cern.ch/work/p/pigrange/daemonflux/tools/cascade3d")
sys.path.insert(0, "/afs/cern.ch/work/p/pigrange/daemonflux/tools/cascade3d/gates")
import assemble3d as A3
import kernelset as K
import g2_7
ks = K.KernelSet.load(g2_7.KS_PATH)
f = np.load(sys.argv[1])
p0 = A3.phi0_cells(f["mu0"], f["I"], ks)
c0 = np.load(g2_7.N3 + "/c2/solver/caps_M8/cap10_B/cells_M8.npz")["phi_0"]
m = float(np.abs(p0 / c0 - 1).max())
print(f"phi_0 of this level against level 0: largest move {m:.3e}")
sys.exit(0 if m <= 0.005 else 1)
PYEOF
    fi
  done
  [ -e $D/cells_M8.npz ] || taskset -c 0-3 $PY $G/run_solve3d.py combine $D \
    --tags b1,b2,b3,b4 --M 8 --partial "" --out cells_M8.npz
done
if [ -e $OUT/esub4/cells_M8.npz ] && [ -e $OUT/esub16/cells_M8.npz ]; then
  mkdir -p $N3/c2/solver/gates/G2.9
  taskset -c 0-3 $PY $G/g2_9.py --level1 $OUT/esub4 --level2 $OUT/esub16 \
    > $N3/c2/solver/gates/G2.9/g2_9.log 2>&1
  echo "g2_9 exit $?"
fi
