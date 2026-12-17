#!/usr/bin/env python3
"""
Experiment 1 - paired readouts on the frozen orbitals.

The paper reports that rejection barely changes from 70% to 60% efficiency
(94 to 102) and concludes the loss "cannot be attributed to the reduction to
three coordinates alone", but it cannot say what does cause it.  Its own
limitations section lists the missing test: "paired readouts (logistic
regression on orbitals, PSD on the bottleneck)".

This script runs that test.  The geometry, the operator and the orbitals are
untouched; only the map from orbitals to score changes:

  psd_published        f^T M_b f with M_b from the saved bundle
  psd_refit            the same PSD family refitted on the fitting split
  logistic_state       linear in the normalised state
  calibrated_quadratic the SAME ranking family as PSD, with a monotone link
  logistic_orbitals    linear in the unnormalised orbitals (keeps |r(x)|)
  spectral_llr         the closed-form expansion, zero fitted parameters

Development discipline: readouts are fitted on --fit-role and compared on
--eval-role, which defaults to a development split.  Point --eval-role at
independent_test only once, for the final numbers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from npor_journal.orbital_io import FrozenNPOR, load_cached
from npor_journal import readouts, wp


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True, help="path to the DG-NPOR directory")
    p.add_argument("--model-dir", required=True, help="directory with the joblib bundle")
    p.add_argument("--h5-file", required=True, help="mc-flavtag-ttbar-small.h5")
    p.add_argument("--fit-role", default="derivative_gate",
                   help="split the readouts are fitted on")
    p.add_argument("--eval-role", default="wp_validation",
                   help="split they are compared on; use independent_test once")
    p.add_argument("--tail-weight", type=float, default=1.5,
                   help="SLR inner-product tilt towards large |log-odds|")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--cache", default="outputs/cache")
    p.add_argument("--output", default="outputs/exp01_paired_readouts")
    return p.parse_args(argv)


def get_split(frozen, role, cache_dir):
    cached = Path(cache_dir) / f"orbitals_{role}.npz"
    if cached.exists():
        print(f"  [{role}] cached")
        return load_cached(cached)
    print(f"  [{role}] encoding from HDF5 ...", flush=True)
    frozen.cache(role, cache_dir)
    return load_cached(cached)


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)

    frozen = FrozenNPOR(args.model_dir, args.h5_file, args.repo)
    print(f"selected orbitals: {frozen.selected.tolist()}")
    print(f"available roles  : {frozen.available_roles()}")
    fit = get_split(frozen, args.fit_role, args.cache)
    ev = get_split(frozen, args.eval_role, args.cache)
    if np.intersect1d(fit.event_number, ev.event_number).size:
        raise RuntimeError(
            "Fitting and evaluation splits share events; choose disjoint roles."
        )

    sel = frozen.selected
    scores, notes = {}, {}

    scores["psd_published"] = ev.psd
    try:
        refit, _ = readouts.psd_refit(fit.state, fit.y, ev.state)
        scores["psd_refit_same_family"] = refit
    except Exception as error:                      # noqa: BLE001
        notes["psd_refit"] = f"skipped: {error}"
    scores["logistic_state"] = readouts.logistic_on_state(fit.state, fit.y, ev.state)
    scores["calibrated_quadratic"] = readouts.calibrated_quadratic(
        fit.state, fit.y, ev.state)
    scores["logistic_orbitals_unnormalised"] = readouts.logistic_on_orbitals(
        fit.Phi_raw, fit.y, ev.Phi_raw, sel)
    slr, slr_info = readouts.spectral_llr(frozen.model, ev.Phi_raw, tail_weight=0.0)
    scores["spectral_llr_formula"] = slr
    notes["spectral_llr_formula"] = slr_info
    slr_t, slr_t_info = readouts.spectral_llr(
        frozen.model, ev.Phi_raw, tail_weight=args.tail_weight)
    scores[f"spectral_llr_tail_w{args.tail_weight:g}"] = slr_t
    notes[f"spectral_llr_tail_w{args.tail_weight:g}"] = slr_t_info
    for name, key in (("atlas_gn2v01_audit", "GN2v01_paper_Db"),
                      ("atlas_dl1dv01_audit", "DL1dv01_paper_Db")):
        if key in ev.audit:
            scores[name] = ev.audit[key]

    table = wp.table(ev.y, scores)
    table.insert(1, "fit_role", args.fit_role)
    table.insert(2, "eval_role", args.eval_role)
    table.to_csv(out / "TABLE_paired_readouts.csv", index=False)

    comparisons = {}
    for name in scores:
        if name == "psd_published":
            continue
        comparisons[f"{name}_vs_psd_published"] = wp.paired_bootstrap(
            ev.y, scores[name], scores["psd_published"],
            event_number=ev.event_number, n=args.bootstrap)
    (out / "paired_auc_bootstrap.json").write_text(
        json.dumps(comparisons, indent=2), encoding="utf-8")
    (out / "notes.json").write_text(json.dumps(notes, indent=2, default=str),
                                    encoding="utf-8")
    pd.DataFrame({"y": ev.y, "event_number": ev.event_number,
                  **{k: v for k, v in scores.items()}}).to_csv(
        out / "scores.csv.gz", index=False, compression="gzip")

    cols = ["method", "auc"] + [c for c in table.columns
                                if c.startswith("R") and c[1:].isdigit()]
    print("\n" + table[cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nwritten to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
