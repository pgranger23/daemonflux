#!/bin/zsh
# G2.13(b) (stage B; text: stageA/GATES_STAGE_A_1m.md, decision 2 of _1n; plan:
# stageB/PHASE_B4_PLAN.md Q4): the residual solves of the three members at the n of
# G2.12 (inputs: caps_G213b/n<NN>/inputs/, made by gates/g2_13b.py inputs --n N),
# then gates/g2_13b.py evaluate --n N.  A member whose input is that of a G2.11e
# solve (named in inputs.json) is not solved again.
# Each boundary: 17 tangents in four processes of 5, 4, 4, 4
# (gates/run_resid_solve.py --layers) into its solve directory, then
# run_solve3d.py combine.  ONE PROCESS AT A TIME on the given cores, each under
# /usr/bin/time -v; the code from an export of the commit named on the command line
# (git archive, without GATES.md and RESULTS_C2.md) into stageB/code_<sha7>/.
# The gate does not run before the PI has answered on its limit (_1t): the manager
# starts this driver.
# Guards and checks (gates/check_block_B1.py; log caps_G213b/n<NN>/checks.jsonl):
#   - before every process: the sha256 of the input against inputs.json (exit 6);
#     at least 28 GB available (exit 3); the core-h of every time file under
#     caps_G213b/n<NN>/ (renamed ones included) plus its estimate at most 12 (exit 5);
#   - during every process: resident memory polled every 10 s, killed above 30 GB
#     (own PIDs only; exit 8); after it a time -v peak above 30 GB (exit 8);
#   - after every process: the primal against caps_G29/level1 and control (i)
#     (exit 4);
#   - an existing tangents file is skipped and checked again, never overwritten; an
#     existing result file ends the driver with the gate's verdict.
# Exit codes: 0 PASS; 1 FAIL; 2 usage; 3 memory available; 4 a check; 5 core-h
#   guard; 6 input; 7 export; 8 memory above 30 GB; 9 the script failed; 11 a solve
#   process failed.
# Usage: zsh tools/cascade3d/gates/run_g2_13b.sh --n N --commit SHA [--cores 0-3]
#        [--dry-run]
source /home/pigrange/mc3d_work/runs/native3d/env.sh
S=$N3/c2/solver
ROOT0=${G213B_ROOT:-$S/caps_G213b}          # overrides for tests only
GOUT=${G213B_OUT:-$S/gates/G2.13b}
CORES=0-3
DRY=0
COMMIT=""
N=""
while (( $# )); do
  case $1 in
    --dry-run) DRY=1 ;;
    --cores) shift; CORES=$1 ;;
    --commit) shift; COMMIT=$1 ;;
    --n) shift; N=$1 ;;
    *) echo "unknown argument $1"; exit 2 ;;
  esac
  shift
done
[[ $N == <-> ]] || { echo "--n N is required"; exit 2; }
NN=$(printf %02d $N)
ROOT=$ROOT0/n$NN
IN=$ROOT/inputs
BATCH=("0c,1c,1s,2c,2s" "3c,3s,4c,4s" "5c,5s,6c,6s" "7c,7s,8c,8s")
EST=(1.10 0.84 0.83 0.84)
BUDGET=12
MEM_KB=$(( 30 * 1024 * 1024 ))
if [[ -z $COMMIT ]]; then
  (( DRY )) || { echo "--commit SHA is required"; exit 2; }
  FULL="(none: dry run)"; SHORT="none"
else
  FULL=$(git -C $R rev-parse --verify "$COMMIT^{commit}") || { echo "unknown commit"; exit 2; }
  SHORT=${FULL[1,7]}
fi
EXP=$S/stageB/code_$SHORT

labels() {   # label, solve dir, input file, solve | reused
  $PY - "$IN" "$ROOT" <<'PYEOF'
import json, os, sys
d, root = sys.argv[1], sys.argv[2]
rec = json.load(open(os.path.join(d, "inputs.json")))["inputs"]
for lab, info in rec.items():
    own = os.path.realpath(info["solve_dir"]).startswith(os.path.realpath(root))
    print(lab, info["solve_dir"], info["file"], "solve" if own else "reused")
PYEOF
}
check_input() {
  $PY - "$IN" "$1" <<'PYEOF'
import hashlib, json, os, sys
d, lab = sys.argv[1], sys.argv[2]
info = json.load(open(os.path.join(d, "inputs.json")))["inputs"][lab]
p = info["file"]
if not os.path.exists(p):
    print(f"missing {p}"); sys.exit(1)
h = hashlib.sha256(open(p, "rb").read()).hexdigest()
print(f"{p}: sha256 {h[:16]}... {'ok' if h == info['sha256'] else 'DIFFERS'}")
sys.exit(0 if h == info["sha256"] else 1)
PYEOF
}

[ -e $IN/inputs.json ] || { echo "no inputs ($IN/inputs.json): stop"; exit 6; }
echo "plan: G2.13(b) at n = $N; commit $FULL; code $EXP; cores $CORES; one process" \
  "at a time; guard $BUDGET core-h, 30 GB"
while read lab dir file what; do
  check_input $lab || { echo "input check failed: stop"; exit 6; }
  if [[ $what == reused ]]; then
    echo "  $lab: reused solve $dir (not run twice)"; continue
  fi
  for i in 1 2 3 4; do
    st="to run"; [ -e $dir/tangents_b$i.npz ] && st="done"
    echo "  $lab b$i: run_resid_solve.py $dir --deficit-file $file --orders" \
      "${BATCH[$i]} --batch 5 --tag b$i --layers (estimate ${EST[$i]} core-h) [$st]"
  done
done < <(labels)
echo "  then: g2_13b.py evaluate --n $N -> $GOUT"
if [ -e $GOUT/G2.13b_n$NN.json ]; then
  v=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['verdict'])" \
      $GOUT/G2.13b_n$NN.json)
  echo "result file exists: $v; nothing redone"
  [[ $v == PASS ]] && exit 0
  exit 1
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

LAB=$ROOT/labels_$(date +%Y%m%d_%H%M%S).txt
labels > $LAB
while read lab D file what; do
  [[ $what == reused ]] && continue
  mkdir -p $D
  echo "$FULL" > $D/commit_$(date +%Y%m%d_%H%M%S).txt
  for i in 1 2 3 4; do
    if [ -e $D/tangents_b$i.npz ]; then
      echo "$lab b$i exists, skipped (checked again)"; checks $D/tangents_b$i.npz
      continue
    fi
    check_input $lab || { echo "input check failed: stop"; exit 6; }
    used=$(used_coreh)
    if (( used + ${EST[$i]} > BUDGET )); then
      echo "$lab b$i: $used core-h used + ${EST[$i]} would pass $BUDGET: stop"; exit 5
    fi
    avail=$(free -g | awk '/Mem:/{print $7}')
    echo "$lab b$i start $(date +%T) available ${avail} GB, used $used core-h"
    [ $avail -lt 28 ] && { echo "less than 28 GB available, stop"; exit 3; }
    [ -e $D/b$i.log ] && mv $D/b$i.log $D/b$i.log.$(date +%s)
    [ -e $D/b$i.time ] && mv $D/b$i.time $D/b$i.time.$(date +%s)
    taskset -c $CORES /usr/bin/time -v -o $D/b$i.time $PY $G/run_resid_solve.py $D \
      --deficit-file $file --orders ${BATCH[$i]} --batch 5 --tag b$i \
      --layers > $D/b$i.log 2>&1 &
    tp=$!
    peak=0; killed=0
    while kill -0 $tp 2>/dev/null; do
      rss=$(ps -o rss= --ppid $tp 2>/dev/null | awk '{s += $1} END {print s + 0}')
      (( rss > peak )) && peak=$rss
      if (( rss > MEM_KB && ! killed )); then
        echo "$lab b$i: resident ${rss} kB above 30 GB: killing its process"
        for c in $(ps -o pid= --ppid $tp); do kill $c; done
        killed=1
      fi
      sleep 10
    done
    wait $tp; rc=$?
    echo "$lab b$i exit $rc $(date +%T), polled peak $(( peak / 1024 )) MB"
    grep -E "User time|System time|Maximum resident|Elapsed" $D/b$i.time
    (( killed )) && { [ -e $D/tangents_b$i.npz ] && mv $D/tangents_b$i.npz \
      $D/tangents_b$i.npz.killed.$(date +%s); exit 8; }
    [ $rc -eq 0 ] || { echo "solve process failed: stop"; exit 11; }
    mx=$(awk -F': ' '/Maximum resident/{print $2}' $D/b$i.time)
    (( mx > MEM_KB )) && { echo "$lab b$i: peak ${mx} kB above 30 GB: stop"; exit 8; }
    checks $D/tangents_b$i.npz
  done
  if [ ! -e $D/cells_M8.npz ]; then
    taskset -c $CORES /usr/bin/time -v -o $D/combine.time $PY $G/run_solve3d.py \
      combine $D --tags b1,b2,b3,b4 --M 8 --partial "" --out cells_M8.npz \
      > $D/combine.log 2>&1 || { echo "combine failed: stop"; exit 11; }
  fi
done < $LAB
mkdir -p $GOUT
lg=$GOUT/g2_13b_n$NN.log
[ -e $lg ] && mv $lg $lg.$(date +%s)
taskset -c $CORES /usr/bin/time -v -o $ROOT/evaluate.time.$(date +%s) $PY $G/g2_13b.py \
  evaluate --n $N > $lg 2>&1
rc=$?
echo "g2_13b.py evaluate exit $rc"
(( rc == 0 || rc == 1 )) || { echo "the script failed (see $lg): stop"; exit 9; }
exit $rc
