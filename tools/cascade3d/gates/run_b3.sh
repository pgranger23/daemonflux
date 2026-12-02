#!/bin/zsh
# Stage B, step B3 (stageB/PHASE_B1_PLAN.md): the family in NP parts, the
# registered G2.11, the basis, the deficits of the vectors 0..6, the lattice at
# step 1 in NP parts.  One process per core of CORES (at most 16), each under
# /usr/bin/time -v; nothing is overwritten (each step refuses an existing output).
# Usage: zsh tools/cascade3d/gates/run_b3.sh "4 5 6 ... 19"
source /home/pigrange/mc3d_work/runs/native3d/env.sh
S=$N3/c2/solver
B3=$S/stageB/b3
T=$S/stageB/b3/time
mkdir -p $T
cores=(${=1})
NP=${#cores}
(( NP <= 16 )) || { echo "at most 16 cores"; exit 2; }
run_parts() {   # $1 = subcommand label, rest = extra args
  local lab=$1; shift
  local pids=()
  for k in $(seq 0 $((NP - 1))); do
    taskset -c ${cores[$((k + 1))]} /usr/bin/time -v -o $T/${lab}_$k.time \
      $PY $R/tools/cascade3d/family_b.py "$@" $B3 --part $k --nparts $NP \
      > $T/${lab}_$k.log 2>&1 &
    pids+=($!)
  done
  local bad=0
  for p in $pids; do wait $p || bad=1; done
  return $bad
}
echo "family $(date +%T)"
run_parts family family || { echo "family failed"; exit 1; }
echo "G2.11 $(date +%T)"
taskset -c ${cores[1]}-${cores[4]} /usr/bin/time -v -o $T/g2_11.time \
  $PY $R/tools/cascade3d/gates/g2_11.py --family $B3 > $T/g2_11.log 2>&1
echo "G2.11 exit $?"
$PY - $S/gates/G2.11/G2.11.json <<'PYEOF' || { echo "stop point 1 met: stop"; exit 9; }
import json, sys
d = json.load(open(sys.argv[1]))
r = [d["levels"][k]["r_3e-3"] for k in ("1", "0")]
print("r at 0.003, level 1 and 0:", r)
sys.exit(0 if all(x is not None and x <= 150 for x in r) else 1)
PYEOF
echo "basis $(date +%T)"
taskset -c ${cores[1]}-${cores[4]} /usr/bin/time -v -o $T/basis.time \
  $PY $R/tools/cascade3d/family_b.py basis $B3 > $T/basis.log 2>&1 || { echo "basis failed"; exit 1; }
echo "modes $(date +%T)"
taskset -c ${cores[1]}-${cores[4]} /usr/bin/time -v -o $T/modes.time \
  $PY $R/tools/cascade3d/family_b.py modes $B3 --n 7 > $T/modes.log 2>&1 || { echo "modes failed"; exit 1; }
echo "lattice step 1 $(date +%T)"
run_parts lattice1 lattice --step 1 || { echo "lattice failed"; exit 1; }
echo "done $(date +%T)"
