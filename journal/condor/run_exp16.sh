#!/bin/bash
# Experiment 16 (lambda_pi = 0 development results) on a trained v2 model. No training;
# the job stops if the model of this seed is missing. The locked test is
# never opened.
set -o pipefail
NPOR_BASE=${NPOR_BASE:?set NPOR_BASE to the directory that holds DG-NPOR-fix, npor_journal, runs_v2 and journal_results_v2}
SEED=$1
source /cvmfs/sft.cern.ch/lcg/views/LCG_110/x86_64-el9-gcc13-opt/setup.sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2

REPO=$NPOR_BASE/DG-NPOR-fix
JETSET=/eos/opendata/atlas/datascience/ATLAS-FTAG-2023-05/mc-flavtag-ttbar-small.h5
WORK=$NPOR_BASE/npor_journal
MODEL=$NPOR_BASE/runs_v2/seed_$SEED
OUT=$NPOR_BASE/journal_results_v2/seed_$SEED

echo "seed $SEED  host: $(hostname)  start: $(date)"
grep -q selection_role_fix_v1 "$REPO/engines/dg_npor/run_self_configuring_nn_scan.py" \
  || { echo "repository copy is not patched: $REPO"; exit 1; }

# The EOS mount on some batch nodes refuses /eos/opendata ("Permission
# denied"). Copy the file to the job's local disk: first through the mount,
# otherwise with xrdcp from the public EOS instance. Same bytes, local reads.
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
JETSET="$LOCAL_H5"

[ -f "$MODEL/trained_self_configuring_dg_npor_v9.joblib" ] || { echo "no model for seed $SEED"; exit 1; }
mkdir -p "$OUT"
cd "$WORK" || exit 1
echo "=== exp16_lambda0_dev  $(date) ==="
if python -u exp16_lambda0_dev.py --repo "$REPO" --model-dir "$MODEL" --h5-file "$JETSET" \
     --cache "$OUT/cache" --output "$OUT/exp16_lambda0_dev"; then
  echo "--- exp16_lambda0_dev OK"
else
  echo "--- exp16_lambda0_dev FAILED"
fi
echo; echo "bitti: $(date)"
