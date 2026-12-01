#!/bin/zsh
# G2.11d (stage A; registered 2026-12-01, stageA/GATES_STAGE_A_1h.md): the two
# boundary solves in the frozen state of caps_M8/cap10_B whose deficit is a residual
# of the basis of G2.11b (export: gates/export_resid_G211d.py), then gates/g2_11d.py.
#   r21 -> $N3/c2/solver/caps_G211d/r21/   (inputs/resid_r21.npz)
#   r50 -> $N3/c2/solver/caps_G211d/r50/   (inputs/resid_r50.npz)
# Each boundary: 17 tangents in four processes of 5, 4, 4, 4 (gates/run_resid_solve.py),
# ONE PROCESS AT A TIME on the given cores (default 0-3), each under /usr/bin/time -v.
# Measured on cap10_B: 1.07, 0.81, 0.80, 0.81 core-h and 19.7 / 17.0 GB peak.
# Stops:
#   - an existing tangents file is skipped, never overwritten;
#   - an input file missing, or its sha256 not the one of inputs/export.json (exit 6);
#   - less than 28 GB available before a process (exit 3);
#   - guard: a process does not start if the core-h of the time files already in
#     caps_G211d/r*/ plus its own estimate pass 7.3 core-h (exit 5);
#   - after every process its primal (I, F_ground) must equal the frozen primal of
#     caps_M8/cap10_B bit for bit (exit 4).
# Usage: zsh tools/cascade3d/gates/run_resid_G211d.sh [--dry-run] [--cores 0-3]
#        [r21 r50]
source /home/pigrange/mc3d_work/runs/native3d/env.sh
OUT=${CAPS_G211D:-$N3/c2/solver/caps_G211d}   # override for tests only
FROZEN=$N3/c2/solver/caps_M8/cap10_B
G=$R/tools/cascade3d/gates
CORES=0-3
DRY=0
which=()
while (( $# )); do
  case $1 in
    --dry-run) DRY=1 ;;
    --cores) shift; CORES=$1 ;;
    r21|r50) which+=($1) ;;
    *) echo "unknown argument $1"; exit 2 ;;
  esac
  shift
done
(( ${#which} )) || which=(r21 r50)
BATCH=("0c,1c,1s,2c,2s" "3c,3s,4c,4s" "5c,5s,6c,6s" "7c,7s,8c,8s")
EST=(1.07 0.81 0.80 0.81)
BUDGET=7.3

used_coreh() {
  $PY - "$OUT" <<'PYEOF'
import glob, re, sys
t = 0.0
for f in glob.glob(sys.argv[1] + "/r*/b*.time"):
    s = open(f).read()
    u = re.search(r"User time \(seconds\): ([\d.]+)", s)
    y = re.search(r"System time \(seconds\): ([\d.]+)", s)
    if u and y:
        t += float(u.group(1)) + float(y.group(1))
print(f"{t / 3600:.4f}")
PYEOF
}

check_input() {
  $PY - "$OUT/inputs" "$1" <<'PYEOF'
import hashlib, json, os, sys
d, tag = sys.argv[1], sys.argv[2]
p = os.path.join(d, f"resid_{tag}.npz")
if not os.path.exists(p):
    print(f"missing {p}"); sys.exit(1)
want = json.load(open(os.path.join(d, "export.json")))["ranks"][tag[1:]]["sha256"]
h = hashlib.sha256(open(p, "rb").read()).hexdigest()
print(f"{p}: sha256 {h[:16]}... {'ok' if h == want else 'DIFFERS'}")
sys.exit(0 if h == want else 1)
PYEOF
}

echo "plan: residuals ${which}; cores $CORES; one process at a time; budget $BUDGET core-h"
for b in $which; do
  for i in 1 2 3 4; do
    echo "  $b b$i: run_resid_solve.py $OUT/$b --deficit-file $OUT/inputs/resid_$b.npz" \
      "--orders ${BATCH[$i]} --batch 5 --tag b$i (estimate ${EST[$i]} core-h)"
  done
  echo "  $b: run_solve3d.py combine --tags b1,b2,b3,b4 --M 8 --partial '' --out cells_M8.npz"
done
echo "  then: g2_11d.py --root $OUT"
echo "  projected: ${#which} x 3.49 core-h; peak about 20 GB (b1)"
for b in $which; do check_input $b || { echo "input check failed: stop"; exit 6; }; done
(( DRY )) && { echo "dry run: nothing started"; exit 0; }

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
    taskset -c $CORES /usr/bin/time -v -o $D/b$i.time $PY $G/run_resid_solve.py $D \
      --deficit-file $OUT/inputs/resid_$b.npz --orders ${BATCH[$i]} --batch 5 \
      --tag b$i > $D/b$i.log 2>&1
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
if [ -e $OUT/r21/cells_M8.npz ] && [ -e $OUT/r50/cells_M8.npz ]; then
  mkdir -p $N3/c2/solver/gates/G2.11d
  if [ -e $N3/c2/solver/gates/G2.11d/G2.11d.md ]; then
    echo "G2.11d result exists: not run again"
  else
    taskset -c $CORES $PY $G/g2_11d.py --root $OUT \
      > $N3/c2/solver/gates/G2.11d/g2_11d.log 2>&1
    echo "g2_11d exit $?"
  fi
fi
