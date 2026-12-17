#!/usr/bin/env bash
# Validate the whole workspace on synthetic data. Produces no ATLAS results.
set -euo pipefail
REPO="${1:?usage: run_dry_run.sh /path/to/DG-NPOR}"
M=outputs/dry_run/model
H=outputs/dry_run/SYNTHETIC_NOT_ATLAS.h5
python tools/make_dry_run.py --repo "$REPO" --output outputs/dry_run
for script in exp01_paired_readouts exp02_dimension_scan exp03_controls exp04_orbital_physics; do
  echo "=== $script ==="
  if [ "$script" = exp04_orbital_physics ]; then
    python "$script.py" --repo "$REPO" --model-dir "$M" --h5-file "$H" --role wp_validation
  else
    python "$script.py" --repo "$REPO" --model-dir "$M" --h5-file "$H" \
      --fit-role operator_validation --eval-role wp_validation
  fi
done
