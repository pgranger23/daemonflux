#!/bin/zsh
# Stage B, the second block (vectors 7..25 of the registered basis;
# stageB/PHASE_B3_PLAN.md P2; stageA/GATES_STAGE_A_1t.md, "The sequence" 4).
# Each vector: its deficit file stageB/b5/inputs/mode_JJ.npz (gates/make_modes_b5.py)
# solved as one boundary (gates/run_resid_solve.py --layers: 17 tangents in four
# processes of 5, 4, 4, 4), ONE PROCESS AT A TIME on the given cores, each under
# /usr/bin/time -v, into stageB/solves/vec_JJ/.  The code runs from an export of the
# commit named on the command line (git archive, without GATES.md and RESULTS_C2.md)
# into stageB/code_<sha7>/.
# It starts only after the first block: vec_00..vec_06 complete (four tangents files
# each) and stageB/block_n07/report.md present (exit 10).
# Checks (gates/check_block_B1.py; log stageB/solves/checks_B2.jsonl): after every
# process the primal against caps_G29/level1 and control (i) (exit 4).
# Stops also: an input missing or its sha256 not that of b5/inputs/modes.json
# (exit 6); less than 28 GB available (exit 3); guard: no process starts if the time
# files of vec_07..vec_25 (renamed ones of failed attempts included) plus its
# estimate pass 75 core-h (exit 5).  Existing tangents files are skipped (checked
# again), never overwritten: the driver restarts where it stopped.
# At the end (each skipped if its result exists), with stageB/b5/view as the
# registered inputs (b3's basis and lattice, modes.json with the scales 0..25):
#   gates/b_block_report.py --n 26  -> stageB/block_n26/
#   gates/g2_12.py --n 26           -> gates/G2.12/G2.12_n26.md/.json
# Exit codes: 0 G2.12 passes at n = 26; 21 G2.12 does not pass at n = 26 (next test
#   at n = 31, as registered); 2 usage; 3 memory available; 4 a check; 5 core-h
#   guard; 6 inputs; 7 export; 9 a report or G2.12 failed to run; 10 the first block
#   has not ended; 11 a solve process failed.
# Usage: zsh tools/cascade3d/gates/run_block_B2.sh --commit SHA [--cores 0-3]
#        [--dry-run] [vectors ...]
source /home/pigrange/mc3d_work/runs/native3d/env.sh
S=$N3/c2/solver
OUT=${STAGEB_SOLVES:-$S/stageB/solves}        # overrides for tests only
IN=${STAGEB_B5_INPUTS:-$S/stageB/b5/inputs}
VIEW=${STAGEB_B5_VIEW:-$S/stageB/b5/view}
B1REP=${STAGEB_B1_REPORT:-$S/stageB/block_n07/report.md}
CORES=0-3
DRY=0
COMMIT=""
which=()
while (( $# )); do
  case $1 in
    --dry-run) DRY=1 ;;
    --cores) shift; CORES=$1 ;;
    --commit) shift; COMMIT=$1 ;;
    <->) (( $1 >= 7 && $1 <= 25 )) || { echo "vector $1 is not in 7..25"; exit 2; }
         which+=($1) ;;
    *) echo "unknown argument $1"; exit 2 ;;
  esac
  shift
done
(( ${#which} )) || which=($(seq 7 25))
BATCH=("0c,1c,1s,2c,2s" "3c,3s,4c,4s" "5c,5s,6c,6s" "7c,7s,8c,8s")
EST=(1.10 0.84 0.83 0.84)
BUDGET=75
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
    st="to run"; [ -e $OUT/vec_$jj/tangents_b$i.npz ] && st="done"
    echo "  vec_$jj b$i: run_resid_solve.py $OUT/vec_$jj --deficit-file $IN/mode_$jj.npz" \
      "--orders ${BATCH[$i]} --batch 5 --tag b$i --layers (estimate ${EST[$i]} core-h) [$st]"
  done
done
echo "  then: b_block_report.py --n 26 --b3 $VIEW; g2_12.py --n 26 --b3 $VIEW"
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
[ -e $IN/modes.json ] || { echo "no inputs ($IN/modes.json): stop"; exit 6; }
check_inputs || { echo "input check failed: stop"; exit 6; }
[ -e $VIEW/inputs/modes.json ] || { echo "no view ($VIEW): stop"; exit 6; }
b1=0
for j in 0 1 2 3 4 5 6; do
  for i in 1 2 3 4; do
    [ -e $OUT/vec_0$j/tangents_b$i.npz ] && (( b1++ ))
  done
done
echo "first block: $b1 of 28 tangents files; report $([ -e $B1REP ] && echo present || echo missing)"
if (( b1 < 28 )) || [ ! -e $B1REP ]; then
  echo "the first block has not ended: the second block waits"
  (( DRY )) && { echo "dry run: nothing started"; exit 0; }
  exit 10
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
LOG=$OUT/checks_B2.jsonl

used_coreh() {
  $PY - "$OUT" <<'PYEOF'
import glob, re, sys
t = 0.0
for j in range(7, 26):
    for f in glob.glob(f"{sys.argv[1]}/vec_{j:02d}/b*.time*"):
        s = open(f).read()
        u = re.search(r"User time \(seconds\): ([\d.]+)", s)
        y = re.search(r"System time \(seconds\): ([\d.]+)", s)
        if u and y:
            t += float(u.group(1)) + float(y.group(1))
print(f"{t / 3600:.4f}")
PYEOF
}

checks() {
  $PY $G/check_block_B1.py primal $1 $LOG || { echo "primal: stop"; exit 4; }
  $PY $G/check_block_B1.py layers $1 $LOG || { echo "control (i): stop"; exit 4; }
}

for j in $which; do
  jj=$(printf %02d $j)
  D=$OUT/vec_$jj
  mkdir -p $D
  echo "$FULL" > $D/commit_$(date +%Y%m%d_%H%M%S).txt
  for i in 1 2 3 4; do
    if [ -e $D/tangents_b$i.npz ]; then
      echo "vec_$jj b$i exists, skipped (checked again)"; checks $D/tangents_b$i.npz
      continue
    fi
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
    [ $rc -eq 0 ] || { echo "solve process failed: stop"; exit 11; }
    checks $D/tangents_b$i.npz
  done
done
if (( ${#which} == 19 )); then
  R26=$S/stageB/block_n26/report.md
  if [ ! -e $R26 ]; then
    taskset -c $CORES /usr/bin/time -v -o $OUT/block_n26.time $PY $G/b_block_report.py \
      --n 26 --b3 $VIEW > $OUT/block_n26.log 2>&1
    rc=$?
    echo "b_block_report --n 26 exit $rc"
    [ $rc -eq 0 ] || { echo "the block report failed: stop"; exit 9; }
  fi
  if [ ! -e $S/gates/G2.12/G2.12_n26.json ]; then
    taskset -c $CORES /usr/bin/time -v -o $OUT/g2_12_n26.time $PY $G/g2_12.py \
      --n 26 --b3 $VIEW > $OUT/g2_12_n26.log 2>&1
    echo "g2_12 --n 26 exit $?"
  fi
  v=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['verdict'])" \
      $S/gates/G2.12/G2.12_n26.json) || { echo "G2.12 at n = 26 failed: stop"; exit 9; }
  echo "G2.12 at n = 26: $v"
  [[ $v == PASS ]] && exit 0
  exit 21
fi
echo "done (a subset of the vectors: no report)"
