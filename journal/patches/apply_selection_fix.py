"""Move the final encoder choice off the jets used for reporting.

The repository compares the encoder finalists by light-jet rejection at 70%
b-efficiency on the WP-validation jets, which are also the jets on which
all development results are reported. This patch makes the comparison on
the operator-validation jets instead (a selection-only role, 100k jets),
so WP-validation stays untouched until evaluation.

Usage:  python apply_selection_fix.py /path/to/DG-NPOR
The original file is kept as run_self_configuring_nn_scan.py.orig.
"""
import shutil
import sys
from pathlib import Path

target = Path(sys.argv[1]) / "engines" / "dg_npor" / "run_self_configuring_nn_scan.py"
text = target.read_text()
if "selection_role_fix_v1" in text:
    print("already patched:", target)
    sys.exit(0)

edits = [
    (
        """            probability = model.predict_proba(encoded["wp_validation"])[:, 1]
            working_point = background_rejection_at_signal_efficiency(
                y[wp_validation], probability, 0.70
            )""",
        """            # selection_role_fix_v1: compare finalists on operator-validation
            # jets, never on the WP-validation jets used for reporting.
            probability = model.predict_proba(encoded["operator"])[:, 1]
            working_point = background_rejection_at_signal_efficiency(
                y[operator], probability, 0.70
            )""",
    ),
    (
        """            for name, indices in (
                ("base", base),
                ("operator", operator),
                ("derivative", derivative_gate),
                ("wp_validation", wp_validation),
            ):""",
        """            for name, indices in (
                ("base", base),
                ("operator", operator),
                ("derivative", derivative_gate),
            ):""",
    ),
    (
        """            "selection_rule": "max lower-68 Rlight@70; within 1% choose fewer effective encoder parameters",""",
        """            "selection_rule": "max lower-68 Rlight@70 on operator-validation jets; within 1% choose fewer effective encoder parameters",
            "selection_jets": "operator_validation (WP-validation not used for selection)",""",
    ),
]
for old, new in edits:
    if text.count(old) != 1:
        sys.exit("patch context not found; file differs from the expected version:\n" + old[:120])
    text = text.replace(old, new)

shutil.copy2(target, target.with_name(target.name + ".orig"))
target.write_text(text)
print("patched:", target)
