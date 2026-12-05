#!/bin/zsh
# G2.13(b) in the convention "in" at n = 41 (order AA, AA4): the three residual solves
# M, R1, R2 (inputs caps_G213b_in/n41/inputs/<label>.npz, built by
# gates/g2_13b_in.py inputs; sha256 from inputs.json), each solved as one boundary
# with the layered output (gates/run_resid_solve.py --layers: 17 tangents in four
# processes of 5, 4, 4, 4), ONE PROCESS AT A TIME on the given cores, each under
# /usr/bin/time -v, into caps_G213b_in/n41/<label>/.  The code from an export of the
# commit named on the command line (git archive, without GATES.md and RESULTS_C2.md)
# into stageB/code_<sha7>/ (shared with the block drivers: made under a lock).
# As gates/run_block_extra_in2.sh:
#   - guard: --guard CORE_H is REQUIRED for a run (no default); the time files of the
#     three solves (renamed ones of failed attempts included) plus the estimate of
#     the next process stay within it (exit 5);
#   - less than 28 GB available before a process: stop (exit 3);
#   - checks after every process: the primal against caps_G29/level1 and control (i)
#     (check_block_B1.py; exit 4);
#   - an input missing or its sha256 not that of inputs.json (exit 6); export (exit 7);
#     a solve process failed (exit 11); a lock (exit 12);
#   - a lock directory per label (caps_G213b_in/n41/<label>.lock); a finished
#     tangents file is never written again (skipped and checked again).
# Exit codes: 0 done (or dry run); 2 usage; 3 memory; 4 a check; 5 guard; 6 inputs;
#   7 export; 11 a solve failed; 12 a lock.
# Usage: zsh tools/cascade3d/gates/run_g2_13b_in.sh --commit SHA --guard CORE_H
#        [--cores 0-3] [--dry-run] [labels ...]   (default labels: M R1 R2)
source /home/pigrange/mc3d_work/runs/native3d/env.sh
S=$N3/c2/solver
ROOT=${G213B_IN_ROOT:-$S/caps_G213b_in}/n41     # override for tests only
IN=$ROOT/inputs
CORES=0-3
DRY=0
COMMIT=""
GUARD=""
which=()
while (( $# )); do
  case $1 in
    --dry-run) DRY=1 ;;
    --cores) shift; CORES=$1 ;;
    --commit) shift; COMMIT=$1 ;;
    --guard) shift; GUARD=$1 ;;
    M|R1|R2) (( ${which[(Ie)$1]} )) && { echo "label $1 named twice"; exit 2; }
             which+=($1) ;;
    *) echo "unknown argument $1"; exit 2 ;;
  esac
  shift
done
(( ${#which} )) || which=(M R1 R2)
BATCH=("0c,1c,1s,2c,2s" "3c,3s,4c,4s" "5c,5s,6c,6s" "7c,7s,8c,8s")
EST=(1.10 0.84 0.83 0.84)
if [[ -z $GUARD ]]; then
  (( DRY )) || { echo "--guard CORE_H is required (no default)"; exit 2; }
  GSTR="(none given: required for a run)"
else
  [[ $GUARD == <->(|.<->) ]] || { echo "--guard takes a number of core-h"; exit 2; }
  GSTR="$GUARD core-h"
fi
if [[ -z $COMMIT ]]; then
  (( DRY )) || { echo "--commit SHA is required"; exit 2; }
  FULL="(none: dry run)"; SHORT="none"
else
  FULL=$(git -C $R rev-parse --verify "$COMMIT^{commit}") || { echo "unknown commit"; exit 2; }
  SHORT=${FULL[1,7]}
fi
EXP=$S/stageB/code_$SHORT

echo "plan: G2.13(b) 'in' n = 41, labels ${which}; commit $FULL; code $EXP; cores" \
  "$CORES; one process at a time; guard $GSTR; memory check 28 GB available"
for lab in $which; do
  for i in 1 2 3 4; do
    st="to run"; [ -e $ROOT/$lab/tangents_b$i.npz ] && st="done"
    echo "  $lab b$i: run_resid_solve.py $ROOT/$lab --deficit-file $IN/$lab.npz" \
      "--orders ${BATCH[$i]} --batch 5 --tag b$i --layers (estimate ${EST[$i]} core-h)" \
      "[$st]"
  done
  [ -d $ROOT/$lab.lock ] && echo "  $lab: LOCKED ($(cat $ROOT/$lab.lock/owner 2>/dev/null))"
done
echo "estimate in all [e]: $(( 3.61 * ${#which} )) core-h"

check_inputs() {
  $PY - "$IN" $which <<'PYEOF'
import hashlib, json, os, sys
d = sys.argv[1]
p = os.path.join(d, "inputs.json")
if not os.path.exists(p):
    print(f"missing {p}"); sys.exit(1)
rec = json.load(open(p))["inputs"]
ok = True
for lab in sys.argv[2:]:
    f = os.path.join(d, f"{lab}.npz")
    if not os.path.exists(f) or lab not in rec:
        print(f"missing {f} or its entry"); ok = False; continue
    h = hashlib.sha256(open(f, "rb").read()).hexdigest()
    good = h == rec[lab]["sha256"]
    print(f"{f}: {h[:16]}... {'ok' if good else 'DIFFERS'}; member {rec[lab]['member']}")
    ok = ok and good
sys.exit(0 if ok else 1)
PYEOF
}
check_inputs || { echo "input check failed: stop"; exit 6; }
avail=$(free -g | awk '/Mem:/{print $7}')
echo "available now: ${avail} GB"
(( DRY )) && { echo "dry run: nothing started"; exit 0; }

held=()
release() { for l in $held; do rm -f $l/owner; rmdir $l 2>/dev/null; done }
trap release EXIT
for lab in $which; do
  L=$ROOT/$lab.lock
  if mkdir $L 2>/dev/null; then
    echo "pid $$ host $(hostname) cores $CORES since $(date +%FT%T)" > $L/owner
    held+=($L)
  else
    echo "$lab is locked ($(cat $L/owner 2>/dev/null)): stop"; exit 12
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
LOG=$ROOT/checks_$$.jsonl

used_coreh() {
  $PY - "$ROOT" M R1 R2 <<'PYEOF'
import glob, re, sys
t = 0.0
for lab in sys.argv[2:]:
    for f in glob.glob(f"{sys.argv[1]}/{lab}/b*.time*"):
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

for lab in $which; do
  D=$ROOT/$lab
  mkdir -p $D
  echo "$FULL" > $D/commit_$(date +%Y%m%d_%H%M%S)_$$.txt
  for i in 1 2 3 4; do
    if [ -e $D/tangents_b$i.npz ]; then
      echo "$lab b$i exists, skipped (checked again)"; checks $D/tangents_b$i.npz
      continue
    fi
    used=$(used_coreh)
    if (( used + ${EST[$i]} > GUARD )); then
      echo "$lab b$i: $used core-h used + ${EST[$i]} would pass $GUARD: stop"; exit 5
    fi
    avail=$(free -g | awk '/Mem:/{print $7}')
    echo "$lab b$i start $(date +%T) available ${avail} GB, used $used core-h"
    [ $avail -lt 28 ] && { echo "less than 28 GB available, stop"; exit 3; }
    [ -e $D/b$i.log ] && mv $D/b$i.log $D/b$i.log.$(date +%s)
    [ -e $D/b$i.time ] && mv $D/b$i.time $D/b$i.time.$(date +%s)
    taskset -c $CORES /usr/bin/time -v -o $D/b$i.time $PY $G/run_resid_solve.py $D \
      --deficit-file $IN/$lab.npz --orders ${BATCH[$i]} --batch 5 --tag b$i \
      --layers > $D/b$i.log 2>&1
    rc=$?
    echo "$lab b$i exit $rc $(date +%T)"
    grep -E "User time|System time|Maximum resident|Elapsed" $D/b$i.time
    [ $rc -eq 0 ] || { echo "solve process failed: stop"; exit 11; }
    checks $D/tangents_b$i.npz
  done
done
echo "done"
exit 0
