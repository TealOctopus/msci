#!/bin/bash
# submit_both.sh  -  set up one snapshot and submit BOTH the counterpoise (CP) and MOO jobs.
#
# Run on the HPC login node (NOT with qsub):
#     bash ~/MSci/submit_both.sh <MOL> <T> [CUTOFF]
# e.g.
#     bash ~/MSci/submit_both.sh L8BO 20000
#     bash ~/MSci/submit_both.sh AmorphousY6 100000
#
# MOL must be a key in common/molecule_dict.py, and the snapshot must be at
#     ~/MSci/Structures/<MOL>/<MOL>_300K_<T>ps.gro
# CUTOFF (Å) defaults to 5. Write it as "5", not "5.0" - it goes into the folder name.
#
# What it does:
#   1. make_cp_jobs.py finds the dimers (init.file etc., MoleculesPBC/) and writes the CP .com files
#   2. submits the CP array job (one Gaussian job per .com file)
#   3. submits the MOO job, which reuses the same init.file / MoleculesPBC from step 1
# Afterwards (when qstat is empty) see the "Next steps" printed at the end.

set -euo pipefail

if [ $# -lt 2 ]; then
    echo "Usage: bash $0 <MOL> <T> [CUTOFF]   e.g. bash $0 L8BO 20000" >&2
    exit 1
fi

MOL=$1
T=$2
CUTOFF=${3:-5}
RUN_NAME="${MOL}_${T}ps_${CUTOFF}A"
RUN_DIR="$HOME/MSci/runs/$RUN_NAME"
GRO="$HOME/MSci/Structures/$MOL/${MOL}_300K_${T}ps.gro"

# ---- checks before doing anything ----
if [ ! -f "$GRO" ]; then
    echo "Can't find the snapshot: $GRO" >&2
    exit 1
fi
if [ -f "$RUN_DIR/Ts_CP.csv" ] || [ -f "$RUN_DIR/Ts_MOO.csv" ]; then
    echo "$RUN_DIR already has results (Ts_CP.csv / Ts_MOO.csv)." >&2
    echo "Move or delete them first if you really want to rerun this snapshot." >&2
    exit 1
fi

eval "$($HOME/miniforge3/bin/conda shell.bash hook)"
conda activate msci

# ---- 1. dimers + CP input files ----
echo "== Making dimers and CP job files for $RUN_NAME"
python "$HOME/MSci/CounterpoiseCode/make_cp_jobs.py" "$MOL" "$T" "$CUTOFF" > /dev/null

NPAIRS=$(wc -l < "$RUN_DIR/init.file")
NJOBS=$(find "$RUN_DIR/CPJobs" -type f -name "*.com" | wc -l)   # exactly what batch_cp.pbs indexes
echo "   $NPAIRS dimers -> $NJOBS Gaussian CP jobs"
if [ "$NJOBS" -eq 0 ]; then
    echo "No CP .com files were made - stopping." >&2
    exit 1
fi

# ---- 2. CP array job ----
cd "$HOME/MSci/CounterpoiseCode/HPCFiles"
CP_ID=$(qsub -J "1-$NJOBS" -v "MOL=$MOL,T=$T,CUTOFF=$CUTOFF" batch_cp.pbs)
echo "== CP submitted:  $CP_ID"

# ---- 3. MOO job ----
cd "$HOME/MSci/MOO"
MOO_ID=$(qsub -v "MOL=$MOL,T=$T,CUTOFF=$CUTOFF" RunAllPairs_OneSnapshot.sh)
echo "== MOO submitted: $MOO_ID"

cat <<NEXT

Next steps, once qstat shows nothing left:
  cd ~/MSci/CounterpoiseCode/HPCFiles
  bash CheckForFailedJobs.sh $RUN_NAME          # failures -> \$EPHEMERAL/outputs_cp/$RUN_NAME/FailedJob.txt
  qsub -v MOL=$MOL,T=$T,CUTOFF=$CUTOFF extract_Ts_batch.pbs
  # when that finishes:
  python ~/MSci/common/gen_comp_csv.py $RUN_NAME
(CP outputs on \$EPHEMERAL are deleted after 30 days - extract the Ts before then.)
NEXT
