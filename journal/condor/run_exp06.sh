#!/bin/bash
# exp06: kNN baselines on the same landmarks and rank correlations.
# Uses the cached geometry from exp03; development roles only.
set -o pipefail
NPOR_BASE=${NPOR_BASE:?set NPOR_BASE to the directory that holds DG-NPOR-fix, npor_journal, runs_v2 and journal_results_v2}
source /cvmfs/sft.cern.ch/lcg/views/LCG_110/x86_64-el9-gcc13-opt/setup.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

REPO=$NPOR_BASE/DG-NPOR/DG-NPOR
JETSET=/eos/opendata/atlas/datascience/ATLAS-FTAG-2023-05/mc-flavtag-ttbar-small.h5
MODEL=$NPOR_BASE/runs/paper_500k
WORK=$NPOR_BASE/npor_journal
OUT=$NPOR_BASE/journal_results/paper_500k

echo "host: $(hostname)  start: $(date)"
cd "$WORK" || exit 1
python -u exp06_baselines_correlation.py --repo "$REPO" --model-dir "$MODEL" \
  --h5-file "$JETSET" --cache "$OUT/cache" --output "$OUT/exp06_baselines_correlation" \
  --bootstrap 300
echo "exit code: $?"
echo "bitti: $(date)"
