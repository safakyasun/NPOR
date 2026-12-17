#!/bin/bash
# Runs exp01-exp04 on the frozen 500k model. Development roles only:
# fit = derivative_gate, evaluate = wp_validation. The locked test is not opened.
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
ls "$MODEL/trained_self_configuring_dg_npor_v9.joblib" || exit 1
mkdir -p "$OUT"
cd "$WORK" || exit 1

COMMON=(--repo "$REPO" --model-dir "$MODEL" --h5-file "$JETSET" --cache "$OUT/cache")

run() {
  name=$1; shift
  echo
  echo "=== $name  $(date) ==="
  if python -u "$name.py" "${COMMON[@]}" --output "$OUT/$name" "$@"; then
    echo "--- $name OK"
  else
    echo "--- $name FAILED"
  fi
}

run exp01_paired_readouts
run exp02_dimension_scan
run exp03_controls
run exp04_orbital_physics

echo
echo "bitti: $(date)"
