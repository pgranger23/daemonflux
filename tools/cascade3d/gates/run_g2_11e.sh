#!/bin/zsh
# G2.11e (stage B; text: stageA/GATES_STAGE_A_1o.md, fixed: _1p.md; plan:
# stageB/PHASE_B1_PLAN.md amendment 2).  The solves of the residuals Δ_n of the basis
# of the setting for the members A and B (inputs: caps_G211e/inputs/, made by
# gates/g2_11e.py inputs), then gates/g2_11e.py evaluate.
#   A_n26, B_n26 -> evaluate --n 26: exit 0 -> end (stop point 1 lifted)
#                                     exit 10 -> A_n51, B_n51 -> evaluate --n 51
# Each boundary: 17 tangents in four processes of 5, 4, 4, 4
# (gates/run_resid_solve.py --layers) into caps_G211e/<label>_n<n>/, then
# run_solve3d.py combine.  ONE PROCESS AT A TIME on the given cores, each under
# /usr/bin/time -v.  The code runs from an export of the commit named on the command
# line (git archive, without GATES.md and RESULTS_C2.md) into stageB/code_<sha7>/.
# Guards and checks (gates/check_block_B1.py; log caps_G211e/checks.jsonl):
#   - before every process: the sha256 of its input against inputs.json (exit 6);
#     at least 28 GB available (exit 3); the core-h of the time files in
#     caps_G211e/ plus its estimate at most 15 (exit 5);
#   - during every process: its resident memory polled every 10 s; above 30 GB the
#     process is killed (own PIDs only) and the driver stops (exit 8); after it the
#     peak of time -v above 30 GB also stops (exit 8);
#   - after every process: the primal against caps_G29/level1 (bit for bit or
#     <= 1e-11) and control (i) (<= 1e-12) (exit 4);
#   - an existing tangents file is skipped and checked again, never overwritten:
#     a restart goes on where it stopped; an existing result or interim file is read,
#     never redone.
# Exit codes: 0 within at n = 26 (stop point 1 lifted); 20 not within at 26, within
#   at 51 (the plan goes on, about 51 vectors); 30 not within at 26 nor at 51 (the
#   recommendation to stop); 2 usage or a file that would be overwritten; 3 memory
#   available; 4 a check failed; 5 core-h guard; 6 inputs; 7 export; 8 memory above
#   30 GB; 9 the script failed; 11 a solve process failed.
# Usage: zsh tools/cascade3d/gates/run_g2_11e.sh --commit SHA [--cores 0-3]
#        [--dry-run]
source /home/pigrange/mc3d_work/runs/native3d/env.sh
S=$N3/c2/solver
ROOT=${G211E_ROOT:-$S/caps_G211e}          # overrides for tests only
GOUT=${G211E_OUT:-$S/gates/G2.11e}
IN=$ROOT/inputs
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
BUDGET=15
MEM_KB=$(( 30 * 1024 * 1024 ))
if [[ -z $COMMIT ]]; then
  (( DRY )) || { echo "--commit SHA is required"; exit 2; }
  FULL="(none: dry run)"; SHORT="none"
else
  FULL=$(git -C $R rev-parse --verify "$COMMIT^{commit}") || { echo "unknown commit"; exit 2; }
  SHORT=${FULL[1,7]}
fi
EXP=$S/stageB/code_$SHORT

state() {   # done / to run
  [ -e $ROOT/$1/tangents_$2.npz ] && echo "done" || echo "to run"
}
echo "plan: G2.11e; commit $FULL; code $EXP; cores $CORES; one process at a time;" \
  "guard $BUDGET core-h, 30 GB"
for lab in A_n26 B_n26 A_n51 B_n51; do
  [[ $lab == A_n51 ]] && echo "  only if evaluate --n 26 exits 10:"
  for i in 1 2 3 4; do
    echo "  $lab b$i: run_resid_solve.py $ROOT/$lab --deficit-file $IN/$lab.npz" \
      "--orders ${BATCH[$i]} --batch 5 --tag b$i --layers (estimate ${EST[$i]}" \
      "core-h) [$(state $lab b$i)]"
  done
  echo "  $lab: run_solve3d.py combine --tags b1,b2,b3,b4 --M 8 --partial '' --out cells_M8.npz"
  [[ $lab == B_n26 ]] && echo "  g2_11e.py evaluate --n 26 -> $GOUT (exit 0: end; 10: go on)"
done
echo "  g2_11e.py evaluate --n 51 -> $GOUT (exit 20 or 30)"
echo "  projected: 2 x 3.6 core-h (4 x 3.6 if n = 51); peak about 20 GB per process"

check_input() {
  $PY - "$IN" "$1" <<'PYEOF'
import hashlib, json, os, sys
d, lab = sys.argv[1], sys.argv[2]
p = os.path.join(d, f"{lab}.npz")
if not os.path.exists(p):
    print(f"missing {p}"); sys.exit(1)
want = json.load(open(os.path.join(d, "inputs.json")))["inputs"][lab]["sha256"]
h = hashlib.sha256(open(p, "rb").read()).hexdigest()
print(f"{p}: sha256 {h[:16]}... {'ok' if h == want else 'DIFFERS'}")
sys.exit(0 if h == want else 1)
PYEOF
}
result_code() {
  $PY -c "import json,sys; print(json.load(open(sys.argv[1]))['exit_code'])" $1
}

[ -e $IN/inputs.json ] || { echo "no inputs ($IN/inputs.json): stop"; exit 6; }
for lab in A_n26 B_n26 A_n51 B_n51; do
  check_input $lab || { echo "input check failed: stop"; exit 6; }
done
if [ -e $GOUT/G2.11e.json ]; then
  code=$(result_code $GOUT/G2.11e.json)
  echo "result file exists ($GOUT/G2.11e.md), exit code $code: nothing redone"
  exit $code
fi
[ -e $GOUT/interim_n26.json ] && echo "interim file exists: n = 26 done, the n = 51 branch"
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
for f in glob.glob(sys.argv[1] + "/*/*.time") + glob.glob(sys.argv[1] + "/*.time"):
    s = open(f).read()
    u = re.search(r"User time \(seconds\): ([\d.]+)", s)
    y = re.search(r"System time \(seconds\): ([\d.]+)", s)
    if u and y:
        t += float(u.group(1)) + float(y.group(1))
print(f"{t / 3600:.4f}")
PYEOF
}

checks() {   # primal and control (i) of one tangents file
  $PY $G/check_block_B1.py primal $1 $LOG || { echo "primal: stop"; exit 4; }
  $PY $G/check_block_B1.py layers $1 $LOG || { echo "control (i): stop"; exit 4; }
}

solve() {    # the four processes and the combine of one input
  local lab=$1 D=$ROOT/$1 i used avail tp rss peak killed rc mx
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
      --deficit-file $IN/$lab.npz --orders ${BATCH[$i]} --batch 5 --tag b$i \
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
}

evaluate() { # g2_11e.py evaluate --n N; prints its exit code
  local n=$1 lg=$GOUT/g2_11e_n$1.log
  mkdir -p $GOUT
  [ -e $lg ] && mv $lg $lg.$(date +%s)
  [ -e $ROOT/evaluate_n$n.time ] && mv $ROOT/evaluate_n$n.time $ROOT/evaluate_n$n.time.$(date +%s)
  taskset -c $CORES /usr/bin/time -v -o $ROOT/evaluate_n$n.time $PY $G/g2_11e.py \
    evaluate --n $n > $lg 2>&1
  echo $?
}

if [ ! -e $GOUT/interim_n26.json ]; then
  solve A_n26
  solve B_n26
  rc=$(evaluate 26)
  echo "g2_11e.py evaluate --n 26 exit $rc"
  case $rc in
    0) echo "within at n = 26: stop point 1 lifted; end"; exit 0 ;;
    10) echo "not within at n = 26: on to n = 51" ;;
    *) echo "the script failed (see $GOUT/g2_11e_n26.log): stop"; exit 9 ;;
  esac
fi
solve A_n51
solve B_n51
rc=$(evaluate 51)
echo "g2_11e.py evaluate --n 51 exit $rc"
case $rc in
  20) echo "within at n = 51: the plan goes on (about 51 vectors)"; exit 20 ;;
  30) echo "not within at n = 51: the recommendation to stop"; exit 30 ;;
  *) echo "the script failed (see $GOUT/g2_11e_n51.log): stop"; exit 9 ;;
esac
