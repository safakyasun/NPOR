#!/bin/bash
# exp08: sensitivity of NPOR vs kNN to graph settings (frozen geometry)
# exp09: truth content of the orbitals (interpretation only)
# Development roles only; uses the cached geometry and orbitals.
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

echo; echo "=== exp08  $(date) ==="
python -u exp08_sensitivity.py --repo "$REPO" --model-dir "$MODEL" --h5-file "$JETSET" \
  --cache "$OUT/cache" --output "$OUT/exp08_sensitivity" && echo "--- exp08 OK" || echo "--- exp08 FAILED"

echo; echo "=== exp09  $(date) ==="
python -u exp09_orbital_truth.py --h5-file "$JETSET" \
  --cache "$OUT/cache" --output "$OUT/exp09_orbital_truth" && echo "--- exp09 OK" || echo "--- exp09 FAILED"

echo; echo "bitti: $(date)"
