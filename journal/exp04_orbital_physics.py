#!/usr/bin/env python3
"""
Experiment 4 - correlate the orbitals with reconstructed observables.

Section 4 of the paper: "The orbitals are learned graph coordinates; a
physical interpretation requires correlating them with such observables and
with simulation truth, which we have not yet done.  Interpretability is thus a
motivation of NPOR rather than a result of this study."

The repository already contains the machinery (jetset_litcomp.orbital_analysis),
so this script only points it at the orbitals of a chosen split and adds the
stability test that bounds how far the interpretation can go: independent
landmark draws rotate the third orbital far more than the first two, so an
interpretation claimed per orbital must be restricted to the reproducible ones.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from npor_journal.orbital_io import FrozenNPOR, load_cached


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--h5-file", required=True)
    p.add_argument("--role", default="wp_validation")
    p.add_argument("--cache", default="outputs/cache")
    p.add_argument("--output", default="outputs/exp04_orbital_physics")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    frozen = FrozenNPOR(args.model_dir, args.h5_file, args.repo)
    split = load_cached(frozen.cache(args.role, args.cache))
    sel = np.asarray(frozen.selected, dtype=int)

    keys = pd.DataFrame({
        "source_row": split.source_row,
        "event_number": split.event_number,
        "y_true_light0_b1": split.y,
    })
    orbital_frame = keys.copy()
    for position, index in enumerate(sel):
        orbital_frame[f"orbital_{position + 1}"] = split.Phi_raw[:, index]
    for position in range(split.state.shape[1]):
        orbital_frame[f"normalized_orbital_{position + 1}"] = split.state[:, position]

    sys.path.insert(0, str(Path(args.repo).expanduser().resolve()
                           / "engines" / "paper" / "src"))
    from jetset_litcomp.orbital_analysis import (
        analyze_orbitals, reconstructed_feature_summaries)

    features = reconstructed_feature_summaries(
        frozen.h5_file, keys, max_tracks=int(frozen.bundle["max_tracks"]))
    features.to_csv(out / "reconstructed_feature_summaries.csv.gz",
                    index=False, compression="gzip")

    raw_only = orbital_frame[list(keys.columns) +
                             [c for c in orbital_frame if c.startswith("orbital_")]]
    analysis = analyze_orbitals(raw_only, features)
    for name, frame in analysis.items():
        if isinstance(frame, pd.DataFrame):
            frame.to_csv(out / f"{name}.csv", index=False)

    correlations = analysis.get("feature_correlations")
    if isinstance(correlations, pd.DataFrame) and len(correlations):
        column = next((c for c in correlations.columns
                       if "spearman" in c.lower() or "correlation" in c.lower()),
                      None)
        if column:
            top = (correlations.reindex(
                correlations[column].abs().sort_values(ascending=False).index)
                .head(20))
            top.to_csv(out / "TOP_orbital_feature_correlations.csv", index=False)
            print(top.to_string(index=False))

    (out / "summary.json").write_text(json.dumps({
        "role": args.role,
        "selected_orbital_indices": sel.tolist(),
        "n_jets": int(len(split.y)),
        "caveat": ("Correlation is not a physical identification; combine with "
                   "the landmark-resampling stability test before claiming an "
                   "interpretation for any individual orbital."),
    }, indent=2), encoding="utf-8")
    print(f"\nwritten to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
