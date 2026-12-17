#!/bin/bash
# Experiment 15: the locked test (b against light), reference model seed 42.
# Opened once: the script refuses to run again on the same output.
set -o pipefail
NPOR_BASE=${NPOR_BASE:?set NPOR_BASE to the directory that holds DG-NPOR-fix, npor_journal, runs_v2 and journal_results_v2}
source /cvmfs/sft.cern.ch/lcg/views/LCG_110/x86_64-el9-gcc13-opt/setup.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

REPO=$NPOR_BASE/DG-NPOR-fix
JETSET=/eos/opendata/atlas/datascience/ATLAS-FTAG-2023-05/mc-flavtag-ttbar-small.h5
WORK=$NPOR_BASE/npor_journal
MODEL=$NPOR_BASE/runs_v2/seed_42
OUT=$NPOR_BASE/journal_results_v2/seed_42

echo "host: $(hostname)  start: $(date)"
grep -q selection_role_fix_v1 "$REPO/engines/dg_npor/run_self_configuring_nn_scan.py" \
  || { echo "repository copy is not patched: $REPO"; exit 1; }
[ -f "$MODEL/trained_self_configuring_dg_npor_v9.joblib" ] || { echo "no model in $MODEL"; exit 1; }
[ -f "$OUT/exp15_locked_test/LOCKED_TEST_STATUS.json" ] && { echo "locked test already scored; nothing run"; exit 1; }
echo "declaration sha256: $(sha256sum $WORK/LOCKED_TEST_DECLARATION.json | cut -c1-64)"

LOCAL_H5="${_CONDOR_SCRATCH_DIR:-/tmp}/mc-flavtag-ttbar-small.h5"
XRD=/cvmfs/sft.cern.ch/lcg/releases/xrootd/5.7.3-c35fa/x86_64-el9-gcc11-opt
for attempt in 1 2 3; do
  if cp "$JETSET" "$LOCAL_H5" 2>/dev/null; then echo "copied via EOS mount"; break; fi
  if LD_LIBRARY_PATH=$XRD/lib64:$XRD/lib "$XRD/bin/xrdcp" -f -s \
       "root://eospublic.cern.ch/$JETSET" "$LOCAL_H5"; then echo "copied via xrdcp"; break; fi
  echo "copy attempt $attempt failed"; sleep 60
done
SIZE=$(stat -c %s "$LOCAL_H5" 2>/dev/null || echo 0)
echo "local file size: $SIZE"
[ "$SIZE" = "3055139850" ] || { echo "input file copy failed"; exit 1; }

cd "$WORK" || exit 1
echo "=== exp15_locked_test  $(date) ==="
if python -u exp15_locked_test.py --repo "$REPO" --model-dir "$MODEL" --h5-file "$LOCAL_H5" \
     --declaration "$WORK/LOCKED_TEST_DECLARATION.json" \
     --cache "$OUT/cache" --output "$OUT/exp15_locked_test"; then
  echo "--- exp15_locked_test OK"
else
  echo "--- exp15_locked_test FAILED"
fi
echo; echo "bitti: $(date)"
