#!/bin/zsh
# Stage B, the extra modes of the reading of k (order U, U2; stageA/GATES_STAGE_A_1z.md).
# The corrected driver: it replaces gates/run_block_extra_in.sh (which stays as
# committed), whose guard summed the time files of all extra modes against one
# block's 18 core-h and which took modes 1 to 10 only.
# Each mode named on the command line (1 to 30; inputs stageB/b9_in/extra_KK.npz,
# sha256 from modes.json for 1-10 and modes_11_30.json for 11-30) is solved as one
# boundary (gates/run_resid_solve.py --layers: 17 tangents in four processes of 5,
# 4, 4, 4), ONE PROCESS AT A TIME on the given cores, each under /usr/bin/time -v, into
# stageB/solves_in/extra_KK/.  The code from an export of the commit named on the
# command line (git archive, without GATES.md and RESULTS_C2.md) into
# stageB/code_<sha7>/.  NOT RELEASED: no extra mode is solved before the second block
# has ended and the PI has been told the result of G2.12 at 26 (entry _1z).
# It starts only after the second block: vec_07..vec_25 complete (exit 10).
# Guard: the time files of the modes named on THIS command line only (renamed ones of
# failed attempts included) plus the estimate of the next process stay within 3.6
# core-h per named mode (exit 5).
# Two instances (other modes, other cores) are safe:
#   - a lock directory stageB/solves_in/extra_KK.lock (mkdir is atomic) is taken for
#     every named mode before anything starts, with this instance's PID, host,
#     cores and start time in it; a mode locked by another live instance, or a
#     stale lock, stops this instance before any solve (exit 12); the locks are
#     released on exit;
#   - each instance writes its own check log stageB/solves_in/checks_<pid>.jsonl;
#   - the export is made under a lock (stageB/code_<sha7>.lock) by the first instance
#     only; the others wait for its COMMIT stamp;
#   - a finished tangents file is never written again (skipped and checked again).
# Checks after every process: the primal against caps_G29/level1 and control (i)
# (exit 4).  Stops also: an input missing or its sha256 not that of its list (exit 6);
# less than 28 GB available before a process (exit 3).
# Exit codes: 0 done; 2 usage; 3 memory; 4 a check; 5 guard; 6 inputs; 7 export;
#   10 the second block has not ended; 11 a solve process failed; 12 a lock.
# Usage: zsh tools/cascade3d/gates/run_block_extra_in2.sh --commit SHA [--cores 0-3]
#        [--dry-run] modes ...
source /home/pigrange/mc3d_work/runs/native3d/env.sh
S=$N3/c2/solver
OUT=${STAGEB_SOLVES_IN:-$S/stageB/solves_in}   # overrides for tests only
IN=${STAGEB_B9_INPUTS:-$S/stageB/b9_in}
BLK=${STAGEB_SOLVES:-$S/stageB/solves}
CORES=0-3
DRY=0
COMMIT=""
which=()
while (( $# )); do
  case $1 in
    --dry-run) DRY=1 ;;
    --cores) shift; CORES=$1 ;;
    --commit) shift; COMMIT=$1 ;;
    <->) (( $1 >= 1 && $1 <= 30 )) || { echo "extra mode $1 is not in 1..30"; exit 2; }
         (( ${which[(Ie)$1]} )) && { echo "mode $1 named twice"; exit 2; }
         which+=($1) ;;
    *) echo "unknown argument $1"; exit 2 ;;
  esac
  shift
done
(( ${#which} )) || { echo "name the modes to solve"; exit 2; }
BATCH=("0c,1c,1s,2c,2s" "3c,3s,4c,4s" "5c,5s,6c,6s" "7c,7s,8c,8s")
EST=(1.10 0.84 0.83 0.84)
BUDGET=$(( 3.6 * ${#which} ))
if [[ -z $COMMIT ]]; then
  (( DRY )) || { echo "--commit SHA is required"; exit 2; }
  FULL="(none: dry run)"; SHORT="none"
else
  FULL=$(git -C $R rev-parse --verify "$COMMIT^{commit}") || { echo "unknown commit"; exit 2; }
  SHORT=${FULL[1,7]}
fi
EXP=$S/stageB/code_$SHORT

echo "plan: extra modes ${which}; commit $FULL; code $EXP; cores $CORES; one process" \
  "at a time; guard $BUDGET core-h (3.6 per named mode)"
for j in $which; do
  jj=$(printf %02d $j)
  for i in 1 2 3 4; do
    st="to run"; [ -e $OUT/extra_$jj/tangents_b$i.npz ] && st="done"
    echo "  extra_$jj b$i: run_resid_solve.py $OUT/extra_$jj --deficit-file $IN/extra_$jj.npz" \
      "--orders ${BATCH[$i]} --batch 5 --tag b$i --layers (estimate ${EST[$i]} core-h) [$st]"
  done
  [ -d $OUT/extra_$jj.lock ] && echo "  extra_$jj: LOCKED ($(cat $OUT/extra_$jj.lock/owner 2>/dev/null))"
done

check_inputs() {
  $PY - "$IN" $which <<'PYEOF'
import hashlib, json, os, sys
d = sys.argv[1]
modes = {}
for name in ("modes.json", "modes_11_30.json"):
    p = os.path.join(d, name)
    if os.path.exists(p):
        modes.update(json.load(open(p))["modes"])
ok = True
for j in sys.argv[2:]:
    p = os.path.join(d, f"extra_{int(j):02d}.npz")
    if not os.path.exists(p) or str(int(j)) not in modes:
        print(f"missing {p} or its list entry"); ok = False; continue
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    good = h == modes[str(int(j))]["sha256"]
    print(f"{p}: {h[:16]}... {'ok' if good else 'DIFFERS'}")
    ok = ok and good
sys.exit(0 if ok else 1)
PYEOF
}
check_inputs || { echo "input check failed: stop"; exit 6; }
b2=0
for j in $(seq 7 25); do
  for i in 1 2 3 4; do
    [ -e $BLK/vec_$(printf %02d $j)/tangents_b$i.npz ] && (( b2++ ))
  done
done
echo "second block: $b2 of 76 tangents files"
if (( b2 < 76 )); then
  echo "the second block has not ended: the extra modes wait"
  (( DRY )) && { echo "dry run: nothing started"; exit 0; }
  exit 10
fi
(( DRY )) && { echo "dry run: nothing started"; exit 0; }

# the locks of the named modes, all before anything starts
mkdir -p $OUT
held=()
release() { for l in $held; do rm -f $l/owner; rmdir $l 2>/dev/null; done }
trap release EXIT
for j in $which; do
  L=$OUT/extra_$(printf %02d $j).lock
  if mkdir $L 2>/dev/null; then
    echo "pid $$ host $(hostname) cores $CORES since $(date +%FT%T)" > $L/owner
    held+=($L)
  else
    own=$(cat $L/owner 2>/dev/null)
    pid=${${own#pid }%% *}
    if [[ -n $pid ]] && kill -0 $pid 2>/dev/null; then
      echo "mode $j is locked by a live instance ($own): stop"
    else
      echo "mode $j has a stale lock ($own): stop; remove $L by hand after a look"
    fi
    exit 12
  fi
done

if [[ ! -e $EXP/COMMIT ]]; then
  if mkdir $EXP.lock 2>/dev/null; then
    mkdir -p $EXP
    git -C $R archive $FULL tools/cascade3d ':(exclude)tools/cascade3d/GATES.md' \
      ':(exclude)tools/cascade3d/RESULTS_C2.md' tools/mc3d tools/mceq3d \
      | tar -x -C $EXP || { rmdir $EXP.lock; echo "export failed"; exit 7; }
    echo $FULL > $EXP/COMMIT
    rmdir $EXP.lock
  else
    for t in $(seq 1 60); do [ -e $EXP/COMMIT ] && break; sleep 5; done
    [ -e $EXP/COMMIT ] || { echo "the export by another instance did not finish: stop"; exit 7; }
  fi
fi
[[ $(cat $EXP/COMMIT) == $FULL ]] || { echo "$EXP holds another commit: stop"; exit 7; }
export PYTHONPATH=$EXP/tools/cascade3d:$EXP/tools/cascade3d/gates:$EXP/tools/mc3d:$EXP/tools/mceq3d:$PYTHONPATH
G=$EXP/tools/cascade3d/gates
LOG=$OUT/checks_$$.jsonl

used_coreh() {
  $PY - "$OUT" $which <<'PYEOF'
import glob, re, sys
t = 0.0
for j in sys.argv[2:]:
    for f in glob.glob(f"{sys.argv[1]}/extra_{int(j):02d}/b*.time*"):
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
  D=$OUT/extra_$jj
  mkdir -p $D
  echo "$FULL" > $D/commit_$(date +%Y%m%d_%H%M%S)_$$.txt
  for i in 1 2 3 4; do
    if [ -e $D/tangents_b$i.npz ]; then
      echo "extra_$jj b$i exists, skipped (checked again)"; checks $D/tangents_b$i.npz
      continue
    fi
    used=$(used_coreh)
    if (( used + ${EST[$i]} > BUDGET )); then
      echo "extra_$jj b$i: $used core-h used + ${EST[$i]} would pass $BUDGET: stop"; exit 5
    fi
    avail=$(free -g | awk '/Mem:/{print $7}')
    echo "extra_$jj b$i start $(date +%T) available ${avail} GB, used $used core-h"
    [ $avail -lt 28 ] && { echo "less than 28 GB available, stop"; exit 3; }
    [ -e $D/b$i.log ] && mv $D/b$i.log $D/b$i.log.$(date +%s)
    [ -e $D/b$i.time ] && mv $D/b$i.time $D/b$i.time.$(date +%s)
    taskset -c $CORES /usr/bin/time -v -o $D/b$i.time $PY $G/run_resid_solve.py $D \
      --deficit-file $IN/extra_$jj.npz --orders ${BATCH[$i]} --batch 5 --tag b$i \
      --layers > $D/b$i.log 2>&1
    rc=$?
    echo "extra_$jj b$i exit $rc $(date +%T)"
    grep -E "User time|System time|Maximum resident|Elapsed" $D/b$i.time
    [ $rc -eq 0 ] || { echo "solve process failed: stop"; exit 11; }
    checks $D/tangents_b$i.npz
  done
done
echo "done"
exit 0
