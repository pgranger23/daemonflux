#!/bin/zsh
# G2.9 (stage A): the two boundary solves of the variation fixed on 2026-12-01
# (stageA/GATES_STAGE_A_1c.md): the moments of the energy treatment, level 1 and
# level 2 (run_solve3d.py run --e-moments 1 | 2) on the state of caps_M8/cap10_B
# (cap of 10 deg, grid B 5 x 1.25, h_ref 0, the sky/ tables, M = 8, the guard of
# G2.7, the same kernel set).  Then combine at M = 8 and gates/g2_9.py.
#   level1 -> $N3/c2/solver/caps_G29/level1/      level2 -> .../level2/
# Each boundary: 17 tangents in four processes of 5, 4, 4, 4, ONE PROCESS AT A TIME
# on the given cores (default 0-3), each under /usr/bin/time -v.  Measured on
# cap10_B: 1.07, 0.81, 0.80, 0.81 core-h and 19.7 / 17.0 GB peak.
# Stops:
#   - a tangents file that exists is never overwritten (skipped; run_solve3d refuses);
#   - less than 28 GB available before a process (exit 3);
#   - guard: a process does not start if the core-h of the time files already in
#     caps_G29/ plus its own estimate pass 7.5 core-h (exit 5);
#   - after every process its primal (I, F_ground) must equal the frozen primal of
#     caps_M8/cap10_B bit for bit (exit 4).
# Usage: zsh tools/cascade3d/gates/run_caps_G29.sh [--dry-run] [--cores 0-3]
#        [level1 level2]
source /home/pigrange/mc3d_work/runs/native3d/env.sh
OUT=${CAPS_G29:-$N3/c2/solver/caps_G29}   # override for tests only
FROZEN=$N3/c2/solver/caps_M8/cap10_B
G=$R/tools/cascade3d/gates
CORES=0-3
DRY=0
which=()
while (( $# )); do
  case $1 in
    --dry-run) DRY=1 ;;
    --cores) shift; CORES=$1 ;;
    level1|level2) which+=($1) ;;
    *) echo "unknown argument $1"; exit 2 ;;
  esac
  shift
done
(( ${#which} )) || which=(level1 level2)
typeset -A LEV
LEV=(level1 1 level2 2)
BATCH=("0c,1c,1s,2c,2s" "3c,3s,4c,4s" "5c,5s,6c,6s" "7c,7s,8c,8s")
EST=(1.07 0.81 0.80 0.81)
BUDGET=7.5

used_coreh() {
  $PY - "$OUT" <<'PYEOF'
import glob, re, sys
t = 0.0
for f in glob.glob(sys.argv[1] + "/level*/b*.time"):
    s = open(f).read()
    u = re.search(r"User time \(seconds\): ([\d.]+)", s)
    y = re.search(r"System time \(seconds\): ([\d.]+)", s)
    if u and y:
        t += float(u.group(1)) + float(y.group(1))
print(f"{t / 3600:.4f}")
PYEOF
}

echo "plan: levels ${which}; cores $CORES; one process at a time; budget $BUDGET core-h"
for b in $which; do
  for i in 1 2 3 4; do
    echo "  $b b$i: run_solve3d.py run $OUT/$b --cap 10 --spacing 5,1.25 --M 8" \
      "--orders ${BATCH[$i]} --batch 5 --tag b$i --e-moments ${LEV[$b]}" \
      "(estimate ${EST[$i]} core-h)"
  done
  echo "  $b: combine --tags b1,b2,b3,b4 --M 8 --partial '' --out cells_M8.npz"
done
echo "  then: g2_9.py --level1 $OUT/level1 --level2 $OUT/level2"
echo "  projected: $(( ${#which} )) x 3.49 core-h"
(( DRY )) && { echo "dry run: nothing started"; exit 0; }

mkdir -p $OUT
for b in $which; do
  D=$OUT/$b
  mkdir -p $D
  (cd $R && git rev-parse HEAD && git status --short tools/cascade3d) \
    > $D/git_head_$(date +%Y%m%d_%H%M%S).txt
  for i in 1 2 3 4; do
    [ -e $D/tangents_b$i.npz ] && { echo "$b b$i exists, skipped"; continue; }
    used=$(used_coreh)
    if (( used + ${EST[$i]} > BUDGET )); then
      echo "$b b$i: $used core-h used + ${EST[$i]} would pass $BUDGET: stop"; exit 5
    fi
    avail=$(free -g | awk '/Mem:/{print $7}')
    echo "$b b$i start $(date +%T) available ${avail} GB, used $used core-h"
    if [ $avail -lt 28 ]; then
      echo "$b b$i: less than 28 GB available, stop"; exit 3
    fi
    [ -e $D/b$i.log ] && mv $D/b$i.log $D/b$i.log.$(date +%s)
    [ -e $D/b$i.time ] && mv $D/b$i.time $D/b$i.time.$(date +%s)
    taskset -c $CORES /usr/bin/time -v -o $D/b$i.time $PY $G/run_solve3d.py run $D \
      --cap 10 --spacing 5,1.25 --M 8 --orders ${BATCH[$i]} --batch 5 --tag b$i \
      --e-moments ${LEV[$b]} > $D/b$i.log 2>&1
    rc=$?
    echo "$b b$i exit $rc $(date +%T)"
    grep -E "User time|System time|Maximum resident|Elapsed" $D/b$i.time
    [ $rc -eq 0 ] || exit $rc
    $PY - $D/tangents_b$i.npz $FROZEN/tangents_b1.npz <<'PYEOF' || exit 4
import sys
import numpy as np
a, f = np.load(sys.argv[1]), np.load(sys.argv[2])
ok = np.array_equal(a["I"], f["I"]) and np.array_equal(a["F_ground"], f["F_ground"])
print("primal bit for bit the frozen primal:", ok)
sys.exit(0 if ok else 1)
PYEOF
  done
  [ -e $D/cells_M8.npz ] || taskset -c $CORES $PY $G/run_solve3d.py combine $D \
    --tags b1,b2,b3,b4 --M 8 --partial "" --out cells_M8.npz
done
if [ -e $OUT/level1/cells_M8.npz ] && [ -e $OUT/level2/cells_M8.npz ]; then
  mkdir -p $N3/c2/solver/gates/G2.9
  if [ -e $N3/c2/solver/gates/G2.9/G2.9.md ]; then
    echo "G2.9 result exists: not run again"
  else
    taskset -c $CORES $PY $G/g2_9.py --level1 $OUT/level1 --level2 $OUT/level2 \
      > $N3/c2/solver/gates/G2.9/g2_9.log 2>&1
    echo "g2_9 exit $?"
  fi
fi
