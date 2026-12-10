#!/bin/zsh
# The pilot of stage 2 (G2.16, order AD): the term (A) of one vector (default 0),
# component north, all orders, readings a1 b2 c1 d1 e0, batches of 3 tangents,
# ONE PROCESS AT A TIME on the given cores (default 0-3), each under /usr/bin/time -v,
# into stageB/pilot/vec_JJ/ (gates/run_pilot_term.py; the processes in the order of
# its plan: fg, fr at the radii 10/30/50 km, H at the three radii).
# The code from an export of the commit named on the command line (git archive,
# without GATES.md and RESULTS_C2.md) into stageB/code_<sha7>/ (under a lock, shared
# with the block drivers).
# Guard (a stop): --guard CORE_H is required for a run (the order: 28).  Before each
#   process: the time files of the pilot's processes (renamed ones of failed attempts
#   included) plus the estimate of the next process stay within the guard (exit 5);
#   during a process: the cpu of every descendant (/proc, utime + stime + cutime +
#   cstime of the live tree) plus the time files stay within it, else the tree is
#   stopped (exit 5).
# Memory: less than 30 GB available before a process: stop (exit 3); a process above
#   20 GB resident: stopped (exit 3).
# Restartable: a file that exists is not run again.  A lock directory
#   stageB/pilot/vec_JJ.lock while it runs (exit 12 if held by a live instance).
# Exit codes: 0 done (or dry run); 2 usage; 3 memory; 5 guard; 7 export; 11 a process
#   failed; 12 a lock.
# Usage: zsh tools/cascade3d/gates/run_pilot.sh --commit SHA --guard CORE_H
#        [--vec 0] [--cores 0-3] [--dryrun]
source /home/pigrange/mc3d_work/runs/native3d/env.sh
S=$N3/c2/solver
CORES=0-3
DRY=0
COMMIT=""
GUARD=""
VEC=0
while (( $# )); do
  case $1 in
    --dryrun|--dry-run) DRY=1 ;;
    --cores) shift; CORES=$1 ;;
    --commit) shift; COMMIT=$1 ;;
    --guard) shift; GUARD=$1 ;;
    --vec) shift; VEC=$1 ;;
    *) echo "unknown argument $1"; exit 2 ;;
  esac
  shift
done
VV=$(printf %02d $VEC)
OUT=${PILOT_OUT:-$S/stageB/pilot/vec_$VV}    # override for tests only
EST_FG=0.64; EST_H=0.64                      # core-h per process [e]
MEMKB=$(( 20 * 1024 * 1024 ))
if [[ -z $GUARD ]]; then
  (( DRY )) || { echo "--guard CORE_H is required (no default)"; exit 2; }
else
  [[ $GUARD == <->(|.<->) ]] || { echo "--guard takes a number of core-h"; exit 2; }
fi
if [[ -z $COMMIT ]]; then
  (( DRY )) || { echo "--commit SHA is required"; exit 2; }
  FULL="(none: dry run)"; SHORT="none"
else
  FULL=$(git -C $R rev-parse --verify "$COMMIT^{commit}") || { echo "unknown commit"; exit 2; }
  SHORT=${FULL[1,7]}
fi
EXP=$S/stageB/code_$SHORT
G=$EXP/tools/cascade3d/gates
echo "plan: pilot vector $VEC, component N; commit $FULL; code $EXP; cores $CORES;" \
  "one process at a time; guard ${GUARD:-(none: required for a run)} core-h;" \
  "memory: 30 GB available before each start, 20 GB per process"
rows=("${(@f)$(PYTHONPATH=$R/tools/cascade3d:$R/tools/cascade3d/gates:$PYTHONPATH \
  $PY $R/tools/cascade3d/gates/run_pilot_term.py plan --out $OUT --vec $VEC)}")
n=0
for r in $rows; do echo "  $r"; (( n++ )); done
echo "processes: $n; estimate [e]: fg/fr $EST_FG core-h, H $EST_H core-h each"
avail=$(free -g | awk '/Mem:/{print $7}')
echo "available now: ${avail} GB"
(( DRY )) && { echo "dry run: nothing started"; exit 0; }

mkdir -p $OUT
L=$OUT.lock
if mkdir $L 2>/dev/null; then
  echo "pid $$ host $(hostname) cores $CORES since $(date +%FT%T)" > $L/owner
else
  echo "locked ($(cat $L/owner 2>/dev/null)): stop"; exit 12
fi
trap 'rm -f $L/owner; rmdir $L 2>/dev/null' EXIT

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

used_s() {
  awk '/User time|System time/{s+=$4}END{printf "%d", s}' $OUT/*.time* 2>/dev/null
}
tree() { local p=$1; echo $p; for c in $(pgrep -P $p); do tree $c; done; }
tck=$(getconf CLK_TCK)
LIM=$(( GUARD * 3600 ))
echo "$FULL" > $OUT/commit_$(date +%Y%m%d_%H%M%S)_$$.txt
for r in $rows; do
  set -- ${=r}
  st=$1
  if [[ $st == fg ]]; then k=""; part=$2; name=$3; else k=$2; part=$3; name=$4; fi
  if [ -e $OUT/$name ]; then echo "$name exists, skipped"; continue; fi
  est=$EST_FG; [[ $st == H ]] && est=$EST_H
  used=$(used_s)
  if (( used + est * 3600 > LIM )); then
    echo "$name: $used core-s used + $est core-h would pass $GUARD core-h: stop"; exit 5
  fi
  avail=$(free -g | awk '/Mem:/{print $7}')
  echo "$name start $(date +%T) available ${avail} GB, used $used core-s"
  [ $avail -lt 30 ] && { echo "less than 30 GB available, stop"; exit 3; }
  tag=${name%.npz}
  [ -e $OUT/$tag.time ] && mv $OUT/$tag.time $OUT/$tag.time.$(date +%s)
  [ -e $OUT/$tag.log ] && mv $OUT/$tag.log $OUT/$tag.log.$(date +%s)
  args=($st --out $OUT --vec $VEC --part $part)
  [[ -n $k ]] && args+=(--radius $k)
  taskset -c $CORES /usr/bin/time -v -o $OUT/$tag.time $PY $G/run_pilot_term.py \
    $args > $OUT/$tag.log 2>&1 &
  top=$!
  stopped=0
  while kill -0 $top 2>/dev/null; do
    ticks=0; rss=0
    for p in $(tree $top); do
      [[ -r /proc/$p/stat ]] || continue
      f=(${=$(sed 's/^.*) //' /proc/$p/stat 2>/dev/null)})
      (( ${#f} > 20 )) || continue
      ticks=$(( ticks + f[12] + f[13] + f[14] + f[15] ))
      rr=$(awk '/VmRSS/{print $2}' /proc/$p/status 2>/dev/null); rss=$(( rss + ${rr:-0} ))
    done
    live=$(( ticks / tck ))
    echo "$(date +%T) $name cpu $live s rss $rss kB used $used s" > $OUT/guard_status.txt
    if (( used + live > LIM || rss > MEMKB )); then
      echo "guard: $name cpu $live s rss $rss kB used $used s: stop $(date +%T)" \
        | tee -a $OUT/guard_status.txt
      for p in $(tree $top); do kill $p 2>/dev/null; done
      stopped=1
      break
    fi
    sleep 10
  done
  wait $top; rc=$?
  echo "$name exit $rc $(date +%T)"
  grep -E "User time|System time|Maximum resident|Elapsed" $OUT/$tag.time
  if (( stopped )); then
    (( rss > MEMKB )) && exit 3
    exit 5
  fi
  [ $rc -eq 0 ] || { echo "process failed: stop"; exit 11; }
done
echo "done"
exit 0
