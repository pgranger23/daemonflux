#!/bin/zsh
# G2.11h (stage B; text: stageA/GATES_STAGE_A_1t.md; plan: stageB/PHASE_B3_PLAN.md
# P1): one solve of Δ = x_2 - x_1 of member A (input stageB/b5/G2.11h/input_A.npz,
# made by gates/g2_11h.py inputs), then gates/g2_11h.py evaluate (reported, no gate).
# The boundary: 17 tangents in four processes of 5, 4, 4, 4
# (gates/run_resid_solve.py --layers) into caps_G211h/A/, then run_solve3d.py
# combine.  ONE PROCESS AT A TIME on the given cores, each under /usr/bin/time -v.  The
# code runs from an export of the commit named on the command line (git archive,
# without GATES.md and RESULTS_C2.md) into stageB/code_<sha7>/.
# It starts only after the first block (stageB/block_n07/report.md exists): one
# boundary solve at a time, step 3 of the sequence after step 2 (exit 10).
# Guards and checks (gates/check_block_B1.py; log caps_G211h/checks.jsonl):
#   - before every process: the sha256 of the input against inputs.json (exit 6);
#     at least 28 GB available (exit 3); the core-h of every time file in
#     caps_G211h/ (renamed ones of failed attempts included) plus its estimate at
#     most 4 (exit 5);
#   - during every process: its resident memory polled every 10 s, killed above
#     30 GB (own PIDs only; exit 8); after it a time -v peak above 30 GB (exit 8);
#   - after every process: the primal against caps_G29/level1 and control (i)
#     (exit 4);
#   - an existing tangents file is skipped and checked again, never overwritten; an
#     existing result file ends the driver (exit 0), nothing redone.
# Exit codes: 0 the result file is there; 2 usage; 3 memory available; 4 a check;
#   5 core-h guard; 6 input; 7 export; 8 memory above 30 GB; 9 the script failed;
#   10 the first block has not ended; 11 a solve process failed.
# Usage: zsh tools/cascade3d/gates/run_g2_11h.sh --commit SHA [--cores 0-3]
#        [--dry-run]
source /home/pigrange/mc3d_work/runs/native3d/env.sh
S=$N3/c2/solver
ROOT=${G211H_ROOT:-$S/caps_G211h}          # overrides for tests only
GOUT=${G211H_OUT:-$S/gates/G2.11h}
IN=${G211H_IN:-$S/stageB/b5/G2.11h}
B1REP=${G211H_B1REPORT:-$S/stageB/block_n07/report.md}
CORES=0-3
DRY=0
COMMIT=""
while (( $# )); do
  case $1 in
    --dry-run) DRY=1 ;;
    --cores) shift; CORES=$1 ;;
    --commit) shift; COMMIT=$1 ;;
    *) echo "unknown argument $1"; exit 2 ;;
  esac
  shift
done
BATCH=("0c,1c,1s,2c,2s" "3c,3s,4c,4s" "5c,5s,6c,6s" "7c,7s,8c,8s")
EST=(1.10 0.84 0.83 0.84)
BUDGET=4
MEM_KB=$(( 30 * 1024 * 1024 ))
if [[ -z $COMMIT ]]; then
  (( DRY )) || { echo "--commit SHA is required"; exit 2; }
  FULL="(none: dry run)"; SHORT="none"
else
  FULL=$(git -C $R rev-parse --verify "$COMMIT^{commit}") || { echo "unknown commit"; exit 2; }
  SHORT=${FULL[1,7]}
fi
EXP=$S/stageB/code_$SHORT
D=$ROOT/A

echo "plan: G2.11h; commit $FULL; code $EXP; cores $CORES; one process at a time;" \
  "guard $BUDGET core-h, 30 GB"
for i in 1 2 3 4; do
  st="to run"; [ -e $D/tangents_b$i.npz ] && st="done"
  echo "  A b$i: run_resid_solve.py $D --deficit-file $IN/input_A.npz --orders" \
    "${BATCH[$i]} --batch 5 --tag b$i --layers (estimate ${EST[$i]} core-h) [$st]"
done
echo "  A: run_solve3d.py combine --tags b1,b2,b3,b4 --M 8 --partial '' --out cells_M8.npz"
echo "  g2_11h.py evaluate -> $GOUT"
echo "  projected: 3.6 core-h; peak about 20 GB per process"

check_input() {
  $PY - "$IN" <<'PYEOF'
import hashlib, json, os, sys
d = sys.argv[1]
p = os.path.join(d, "input_A.npz")
if not os.path.exists(p):
    print(f"missing {p}"); sys.exit(1)
want = json.load(open(os.path.join(d, "inputs.json")))["inputs"]["A"]["sha256"]
h = hashlib.sha256(open(p, "rb").read()).hexdigest()
print(f"{p}: sha256 {h[:16]}... {'ok' if h == want else 'DIFFERS'}")
sys.exit(0 if h == want else 1)
PYEOF
}

[ -e $IN/inputs.json ] || { echo "no input ($IN/inputs.json): stop"; exit 6; }
check_input || { echo "input check failed: stop"; exit 6; }
if [ -e $GOUT/G2.11h.json ]; then
  echo "result file exists ($GOUT/G2.11h.md): nothing redone"; exit 0
fi
if [ ! -e $B1REP ]; then
  echo "the first block has not ended ($B1REP missing): G2.11h waits"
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
LOG=$ROOT/checks.jsonl

used_coreh() {
  $PY - "$ROOT" <<'PYEOF'
import glob, re, sys
t = 0.0
for f in glob.glob(sys.argv[1] + "/**/*.time*", recursive=True):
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

mkdir -p $D
echo "$FULL" > $D/commit_$(date +%Y%m%d_%H%M%S).txt
for i in 1 2 3 4; do
  if [ -e $D/tangents_b$i.npz ]; then
    echo "A b$i exists, skipped (checked again)"; checks $D/tangents_b$i.npz
    continue
  fi
  check_input || { echo "input check failed: stop"; exit 6; }
  used=$(used_coreh)
  if (( used + ${EST[$i]} > BUDGET )); then
    echo "A b$i: $used core-h used + ${EST[$i]} would pass $BUDGET: stop"; exit 5
  fi
  avail=$(free -g | awk '/Mem:/{print $7}')
  echo "A b$i start $(date +%T) available ${avail} GB, used $used core-h"
  [ $avail -lt 28 ] && { echo "less than 28 GB available, stop"; exit 3; }
  [ -e $D/b$i.log ] && mv $D/b$i.log $D/b$i.log.$(date +%s)
  [ -e $D/b$i.time ] && mv $D/b$i.time $D/b$i.time.$(date +%s)
  taskset -c $CORES /usr/bin/time -v -o $D/b$i.time $PY $G/run_resid_solve.py $D \
    --deficit-file $IN/input_A.npz --orders ${BATCH[$i]} --batch 5 --tag b$i \
    --layers > $D/b$i.log 2>&1 &
  tp=$!
  peak=0; killed=0
  while kill -0 $tp 2>/dev/null; do
    rss=$(ps -o rss= --ppid $tp 2>/dev/null | awk '{s += $1} END {print s + 0}')
    (( rss > peak )) && peak=$rss
    if (( rss > MEM_KB && ! killed )); then
      echo "A b$i: resident ${rss} kB above 30 GB: killing its process"
      for c in $(ps -o pid= --ppid $tp); do kill $c; done
      killed=1
    fi
    sleep 10
  done
  wait $tp; rc=$?
  echo "A b$i exit $rc $(date +%T), polled peak $(( peak / 1024 )) MB"
  grep -E "User time|System time|Maximum resident|Elapsed" $D/b$i.time
  (( killed )) && { [ -e $D/tangents_b$i.npz ] && mv $D/tangents_b$i.npz \
    $D/tangents_b$i.npz.killed.$(date +%s); exit 8; }
  [ $rc -eq 0 ] || { echo "solve process failed: stop"; exit 11; }
  mx=$(awk -F': ' '/Maximum resident/{print $2}' $D/b$i.time)
  (( mx > MEM_KB )) && { echo "A b$i: peak ${mx} kB above 30 GB: stop"; exit 8; }
  checks $D/tangents_b$i.npz
done
if [ ! -e $D/cells_M8.npz ]; then
  taskset -c $CORES /usr/bin/time -v -o $D/combine.time $PY $G/run_solve3d.py \
    combine $D --tags b1,b2,b3,b4 --M 8 --partial "" --out cells_M8.npz \
    > $D/combine.log 2>&1 || { echo "combine failed: stop"; exit 11; }
fi
mkdir -p $GOUT
lg=$GOUT/g2_11h.log
[ -e $lg ] && mv $lg $lg.$(date +%s)
taskset -c $CORES /usr/bin/time -v -o $ROOT/evaluate.time.$(date +%s) $PY $G/g2_11h.py \
  evaluate > $lg 2>&1
rc=$?
echo "g2_11h.py evaluate exit $rc"
[ $rc -eq 0 ] || { echo "the script failed (see $lg): stop"; exit 9; }
exit 0
