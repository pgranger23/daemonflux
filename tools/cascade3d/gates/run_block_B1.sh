#!/bin/zsh
# Stage B, the first block (vectors 0..6 of the basis; stageB/PHASE_B1_PLAN.md).
# Each vector: its deficit file stageB/b3/inputs/mode_JJ.npz solved as one boundary
# (gates/run_resid_solve.py --layers: 17 tangents in four processes of 5, 4, 4, 4),
# ONE PROCESS AT A TIME on the given cores, each under /usr/bin/time -v, into
# stageB/solves/vec_JJ/.  The code runs from an export of the commit named on the
# command line (git archive, without GATES.md and RESULTS_C2.md) into
# stageB/code_<sha7>/, with PYTHONPATH set to the export first.
# Checks (gates/check_block_B1.py; log stageB/solves/checks.jsonl):
#   after every process: the primal against caps_G29/level1 (bit for bit or <= 1e-11)
#     and control (i) (sum of the layers against the unsplit response, <= 1e-12);
#   after vector 0: combine, then control (ii) (its cells against
#     caps_G29/level1/cells_M8.npz, bit for bit or <= 1e-10).  A failed check stops.
# Stops also: an input file missing or its sha256 not that of modes.json (exit 6);
# less than 28 GB available (exit 3); guard: no process starts if the time files in
# stageB/solves/ plus its estimate pass 30 core-h (exit 5).  Existing tangents files
# are skipped, never overwritten: the driver restarts where it stopped.
# At the end: gates/b_block_report.py --n 7 (stop point 2 and the 15 km rebuild).
# Usage: zsh tools/cascade3d/gates/run_block_B1.sh --commit SHA [--cores 0-3]
#        [--dry-run] [vectors ...]
source /home/pigrange/mc3d_work/runs/native3d/env.sh
S=$N3/c2/solver
OUT=${STAGEB_SOLVES:-$S/stageB/solves}        # override for tests only
IN=${STAGEB_INPUTS:-$S/stageB/b3/inputs}
CORES=0-3
DRY=0
COMMIT=""
which=()
while (( $# )); do
  case $1 in
    --dry-run) DRY=1 ;;
    --cores) shift; CORES=$1 ;;
    --commit) shift; COMMIT=$1 ;;
    <->) which+=($1) ;;
    *) echo "unknown argument $1"; exit 2 ;;
  esac
  shift
done
(( ${#which} )) || which=(0 1 2 3 4 5 6)
BATCH=("0c,1c,1s,2c,2s" "3c,3s,4c,4s" "5c,5s,6c,6s" "7c,7s,8c,8s")
EST=(1.10 0.84 0.83 0.84)
BUDGET=30
if [[ -z $COMMIT ]]; then
  (( DRY )) || { echo "--commit SHA is required"; exit 2; }
  FULL="(none: dry run)"; SHORT="none"
else
  FULL=$(git -C $R rev-parse --verify "$COMMIT^{commit}") || { echo "unknown commit"; exit 2; }
  SHORT=${FULL[1,7]}
fi
EXP=$S/stageB/code_$SHORT

echo "plan: vectors ${which}; commit $FULL; code $EXP; cores $CORES; one process at a time"
for j in $which; do
  jj=$(printf %02d $j)
  for i in 1 2 3 4; do
    echo "  vec_$jj b$i: run_resid_solve.py $OUT/vec_$jj --deficit-file $IN/mode_$jj.npz" \
      "--orders ${BATCH[$i]} --batch 5 --tag b$i --layers (estimate ${EST[$i]} core-h)"
  done
  [[ $j == 0 ]] && echo "  vec_00: combine, then control (ii) against caps_G29/level1"
done
echo "  then: b_block_report.py --n 7"
echo "  projected: ${#which} x 3.6 core-h; peak about 20 GB per process; guard $BUDGET core-h"

check_inputs() {
  $PY - "$IN" $which <<'PYEOF'
import hashlib, json, os, sys
d = sys.argv[1]
modes = json.load(open(os.path.join(d, "modes.json")))["modes"]
ok = True
for j in sys.argv[2:]:
    p = os.path.join(d, f"mode_{int(j):02d}.npz")
    if not os.path.exists(p):
        print(f"missing {p}"); ok = False; continue
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    good = h == modes[str(int(j))]["sha256"]
    print(f"{p}: {h[:16]}... {'ok' if good else 'DIFFERS'}")
    ok = ok and good
sys.exit(0 if ok else 1)
PYEOF
}
if [[ -e $IN/modes.json ]]; then
  check_inputs || { echo "input check failed: stop"; exit 6; }
else
  echo "no inputs yet ($IN/modes.json)"; (( DRY )) || exit 6
fi
(( DRY )) && { echo "dry run: nothing started"; exit 0; }

if [[ ! -e $EXP/COMMIT ]]; then
  mkdir -p $EXP
  git -C $R archive $FULL tools/cascade3d ':(exclude)tools/cascade3d/GATES.md' \
    ':(exclude)tools/cascade3d/RESULTS_C2.md' tools/mc3d tools/mceq3d \
    | tar -x -C $EXP || { echo "export failed"; exit 7; }
  echo $FULL > $EXP/COMMIT
elif [[ $(cat $EXP/COMMIT) != $FULL ]]; then
  echo "$EXP holds another commit: stop"; exit 7
fi
export PYTHONPATH=$EXP/tools/cascade3d:$EXP/tools/cascade3d/gates:$EXP/tools/mc3d:$EXP/tools/mceq3d:$PYTHONPATH
G=$EXP/tools/cascade3d/gates
LOG=$OUT/checks.jsonl
mkdir -p $OUT

used_coreh() {
  $PY - "$OUT" <<'PYEOF'
import glob, re, sys
t = 0.0
for f in glob.glob(sys.argv[1] + "/vec_*/b*.time"):
    s = open(f).read()
    u = re.search(r"User time \(seconds\): ([\d.]+)", s)
    y = re.search(r"System time \(seconds\): ([\d.]+)", s)
    if u and y:
        t += float(u.group(1)) + float(y.group(1))
print(f"{t / 3600:.4f}")
PYEOF
}

for j in $which; do
  jj=$(printf %02d $j)
  D=$OUT/vec_$jj
  mkdir -p $D
  echo "$FULL" > $D/commit_$(date +%Y%m%d_%H%M%S).txt
  for i in 1 2 3 4; do
    [ -e $D/tangents_b$i.npz ] && { echo "vec_$jj b$i exists, skipped"; continue; }
    used=$(used_coreh)
    if (( used + ${EST[$i]} > BUDGET )); then
      echo "vec_$jj b$i: $used core-h used + ${EST[$i]} would pass $BUDGET: stop"; exit 5
    fi
    avail=$(free -g | awk '/Mem:/{print $7}')
    echo "vec_$jj b$i start $(date +%T) available ${avail} GB, used $used core-h"
    [ $avail -lt 28 ] && { echo "less than 28 GB available, stop"; exit 3; }
    [ -e $D/b$i.log ] && mv $D/b$i.log $D/b$i.log.$(date +%s)
    [ -e $D/b$i.time ] && mv $D/b$i.time $D/b$i.time.$(date +%s)
    taskset -c $CORES /usr/bin/time -v -o $D/b$i.time $PY $G/run_resid_solve.py $D \
      --deficit-file $IN/mode_$jj.npz --orders ${BATCH[$i]} --batch 5 --tag b$i \
      --layers > $D/b$i.log 2>&1
    rc=$?
    echo "vec_$jj b$i exit $rc $(date +%T)"
    grep -E "User time|System time|Maximum resident|Elapsed" $D/b$i.time
    [ $rc -eq 0 ] || exit $rc
    $PY $G/check_block_B1.py primal $D/tangents_b$i.npz $LOG || { echo "primal: stop"; exit 4; }
    $PY $G/check_block_B1.py layers $D/tangents_b$i.npz $LOG || { echo "control (i): stop"; exit 4; }
  done
  if [[ $j == 0 ]]; then
    [ -e $D/cells_M8.npz ] || taskset -c $CORES $PY $G/run_solve3d.py combine $D \
      --tags b1,b2,b3,b4 --M 8 --partial "" --out cells_M8.npz
    $PY $G/check_block_B1.py cells $D $LOG || { echo "control (ii): stop"; exit 4; }
  fi
done
if [[ ${#which} == 7 ]] && [ ! -e $S/stageB/block_n07/report.md ]; then
  taskset -c $CORES $PY $G/b_block_report.py --n 7 > $OUT/block_n07.log 2>&1
  echo "b_block_report exit $?"
fi
