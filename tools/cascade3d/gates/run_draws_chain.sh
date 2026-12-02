#!/bin/zsh
# Stage B, phase 2 (stageB/PHASE_B2_PLAN.md section 4; stageA/GATES_STAGE_A_1s.md,
# "What follows a go"): the family chain of the draws, no solve.
#   - the family of every draw k = 2 .. Kmax (family_b.py family --draw k) in parts,
#     one process per core, into stageB/b4/draw<k>/;
#   - for every K: the family of the mean of the draws 1 .. K (family_mean), its basis
#     (basis_mean; vector 0 stays v_0 of the registered state) into
#     stageB/b4/mean<K>/; the registered G2.11 measure (gates/g2_11.py) into
#     gates/G2.11_K<K>/; the residuals of the held-out members against n and Δ_n of
#     the members A and B of G2.11e (gates/draws_report.py).
# Refuses (exit 6) if a draw that a K needs is incomplete: every table of the 207 of
# draw 1 must be in sky_draws/d<k>/ with the seed of the draw.  Every process under
# /usr/bin/time -v (stageB/b4/time/).  Nothing is overwritten: a step whose output
# exists is skipped, so a restart goes on where the chain stopped.
# Usage: zsh tools/cascade3d/gates/run_draws_chain.sh [--cores "20 21 22 23"]
#        [--K "2 3 4"] [--dry]
source /home/pigrange/mc3d_work/runs/native3d/env.sh
S=$N3/c2/solver
B4=$S/stageB/b4
T=$B4/time
cores=(20 21 22 23)
Ks=(2 3 4)
DRY=0
while (( $# )); do
  case $1 in
    --cores) shift; cores=(${=1}) ;;
    --K) shift; Ks=(${=1}) ;;
    --dry) DRY=1 ;;
    *) echo "unknown argument $1"; exit 2 ;;
  esac
  shift
done
NP=${#cores}
(( NP >= 1 && NP <= 16 )) || { echo "1 to 16 cores"; exit 2; }
for c in $cores; do (( c >= 0 && c <= 47 )) || { echo "bad core $c"; exit 2; }; done
CL=${(j:,:)cores}
Kmax=0; for K in $Ks; do (( K >= 2 && K <= 4 )) || { echo "K in 2..4"; exit 2; }
  (( K > Kmax )) && Kmax=$K; done
FB=$R/tools/cascade3d/family_b.py
G=$R/tools/cascade3d/gates

echo "plan: draws 2..$Kmax (families, $NP parts each, cores $cores); K = $Ks"
for k in $(seq 2 $Kmax); do
  echo "  family of draw $k -> $B4/draw$k/ (est 0.41 core-h)"
done
for K in $Ks; do
  echo "  K = $K: family_mean, basis_mean -> $B4/mean$K/; g2_11.py -> $S/gates/G2.11_K$K/;" \
    "draws_report.py"
done
echo "  estimate: $(( Kmax - 1 )) x 0.41 + ${#Ks} x 0.06 core-h"

$PY - $Kmax <<'PYEOF' || { echo "a draw is incomplete: stop"; exit 6; }
import os, sys
import numpy as np
import boundary as B
import family_b as FB
grid = FB.grid_a()
_F, paths = FB.forb_stack(grid)
ok = True
for k in range(2, int(sys.argv[1]) + 1):
    miss, bad = 0, 0
    for p in paths:
        q = FB.table_of(float(grid.x[p]), float(grid.y[p]), draw=k)
        if q is None:
            miss += 1
            continue
        with np.load(q) as f:
            bad += int(f["seed"]) != FB.draw_seed(k)
    print(f"draw {k}: {len(paths) - miss} of {len(paths)} tables, {bad} other seed")
    ok = ok and miss == 0 and bad == 0
sys.exit(0 if ok else 1)
PYEOF
(( DRY )) && { echo "dry run: nothing started"; exit 0; }
mkdir -p $T

for k in $(seq 2 $Kmax); do
  D=$B4/draw$k
  mkdir -p $D
  pids=()
  for p in $(seq 0 $((NP - 1))); do
    f=$D/family_part$(printf %02d $p)of$(printf %02d $NP).npz
    [ -e $f ] && { echo "draw $k part $p exists, skipped"; continue; }
    taskset -c ${cores[$((p + 1))]} /usr/bin/time -v -o $T/family_d${k}_$p.time \
      $PY $FB family $D --draw $k --part $p --nparts $NP \
      > $T/family_d${k}_$p.log 2>&1 &
    pids+=($!)
  done
  bad=0
  for p in $pids; do wait $p || bad=1; done
  (( bad )) && { echo "family of draw $k failed"; exit 1; }
  echo "family of draw $k done $(date +%T)"
done

for K in $Ks; do
  M=$B4/mean$K
  mkdir -p $M
  if [ ! -e $M/family_part00of01.npz ]; then
    taskset -c $CL /usr/bin/time -v -o $T/family_mean$K.time $PY $FB family_mean $M \
      --draws $K > $T/family_mean$K.log 2>&1 || { echo "family_mean $K failed"; exit 1; }
  fi
  if [ ! -e $M/basis.npz ]; then
    taskset -c $CL /usr/bin/time -v -o $T/basis_mean$K.time $PY $FB basis_mean $M \
      --draws $K > $T/basis_mean$K.log 2>&1 || { echo "basis_mean $K failed"; exit 1; }
  fi
  if [ ! -e $S/gates/G2.11_K$K/G2.11.json ]; then
    taskset -c $CL /usr/bin/time -v -o $T/g2_11_K$K.time $PY $G/g2_11.py --family $M \
      --outdir $S/gates/G2.11_K$K > $T/g2_11_K$K.log 2>&1 || { echo "G2.11 K$K failed"; exit 1; }
  fi
  if [ ! -e $M/residuals.json ]; then
    taskset -c $CL /usr/bin/time -v -o $T/report_K$K.time $PY $G/draws_report.py $M \
      > $T/report_K$K.log 2>&1 || { echo "report K$K failed"; exit 1; }
  fi
  echo "K = $K done $(date +%T)"
done
echo "done"
