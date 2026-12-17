#!/bin/bash
# Protocol-corrected run (v2). The encoder finalist is chosen on
# operator-validation jets (patched repository copy DG-NPOR-fix), so the
# WP-validation jets are used only for the measurements below
# (exp03, 05, 06, 08, 09, 10, 11, 12). The locked test is never opened.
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

if [ ! -f "$MODEL/trained_self_configuring_dg_npor_v9.joblib" ]; then
  echo "=== training  $(date) ==="
  cd "$REPO" || exit 1
  python -u engines/dg_npor/run_self_configuring_nn.py --preset quick --sample 500000 \
    --random-state "$SEED" --h5-file "$JETSET" --output-dir "$MODEL" || exit 1
fi

mkdir -p "$OUT"
cd "$WORK" || exit 1
COMMON=(--repo "$REPO" --model-dir "$MODEL" --h5-file "$JETSET" --cache "$OUT/cache")

run() {
  name=$1; shift
  echo; echo "=== $name  $(date) ==="
  if python -u "$name.py" "$@"; then echo "--- $name OK"; else echo "--- $name FAILED"; fi
}

run exp03_controls              "${COMMON[@]}" --output "$OUT/exp03_controls"
run exp05_dimension_optimum     "${COMMON[@]}" --output "$OUT/exp05_dimension_optimum" --bootstrap 300
run exp06_baselines_correlation "${COMMON[@]}" --output "$OUT/exp06_baselines_correlation"
run exp08_sensitivity           "${COMMON[@]}" --output "$OUT/exp08_sensitivity"
run exp09_orbital_truth --h5-file "$JETSET" --cache "$OUT/cache" --output "$OUT/exp09_orbital_truth"
run exp10_interpretability_controls "${COMMON[@]}" --output "$OUT/exp10_interpretability_controls"
run exp11_tuned_knn_calibration "${COMMON[@]}" --output "$OUT/exp11_tuned_knn_calibration"
run exp12_highlevel_geometry --repo "$REPO" --model-dir "$MODEL" --h5-file "$JETSET" --output "$OUT/exp12_highlevel_geometry"

echo; echo "bitti: $(date)"
