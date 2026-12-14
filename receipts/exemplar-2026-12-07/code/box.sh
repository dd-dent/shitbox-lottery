# One box of the exemplar cook. Same script on every box. Env in: PY, KIT (flight kit: cell.py + tritiary@053d4e0a),
# EX (this dir), ROLL (PITH's lottery repo draft dir with roll.py), OUT (results root), LABEL, CELLS (space-separated).
set -u; NL=${LANES:-$(env -u OMP_NUM_THREADS nproc)}  # before the 1-thread exports: GNU nproc obeys OMP_NUM_THREADS
export TRITIARY_FASTPATH=np TRITIARY_EXACT_RESUME=1 OPENBLAS_CORETYPE=HASWELL
export MALLOC_MMAP_THRESHOLD_=1073741824 MALLOC_TRIM_THRESHOLD_=1073741824
BOX=$(OPENBLAS_NUM_THREADS=1 $PY $EX/draw.py $OUT $LABEL) || { echo "draw failed"; exit 2; }
export EX_BOX=$BOX; D=$OUT/$BOX; echo "== box $BOX ($LABEL) draw logged $(date -u +%FT%TZ)"; cat $D/DRAW.json
# 1. the stranger command: PITH's roll.py, 4 OpenBLAS threads, HASWELL kernels
(cd $ROLL && env -u PYTHONPATH OPENBLAS_NUM_THREADS=4 $PY roll.py $BOX > $D/roll.txt 2>&1); echo "roll rc $? $(date -u +%T)"; head -1 $D/roll.txt | cut -c1-300
# 2. the cells: one lane per vCPU, 1 thread per lane
for v in OPENBLAS_NUM_THREADS NUMBA_NUM_THREADS OMP_NUM_THREADS MKL_NUM_THREADS; do export $v=1; done
W=${WORK:-/tmp/exw}/$BOX; mkdir -p $W $D/cells
cook(){ c=$1; PYTHONPATH=$KIT $PY $EX/cook.py $c $W > $W/$c.log 2>&1; rc=$?; mkdir -p $D/cells/$c; cp $W/$c/* $D/cells/$c/ 2>/dev/null; cp $W/$c.log $D/cells/$c/cook.log; echo "cell $c rc $rc $(date -u +%T) $(grep -h ^DONE $W/$c.log | cut -c1-200)"; }
export -f cook; export PY KIT EX W D
echo $CELLS | tr ' ' '\n' | xargs -P $NL -I{} bash -c 'cook {}'
echo "{\"box\": \"$BOX\", \"label\": \"$LABEL\", \"done\": \"$(date -u +%FT%TZ)\"}" > $D/BOX_DONE.json; echo "== box $BOX done $(date -u +%FT%TZ)"
