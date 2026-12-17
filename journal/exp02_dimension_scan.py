#!/usr/bin/env python3
"""
Experiment 2 - performance against the number of retained orbitals.

Listed in the paper as not reported, and asked for by two referees.  It also
supplies a selection rule with an optimality statement, which ceil(r_PF) does
not have: the residual fraction of the log-odds field left unexplained by K
orbitals, so that K* = min{K : residual(K) <= delta}.

Two curves come out of one pass:
  - truncation residual against K, from the landmark graph alone (no test data)
  - AUC and rejection against K, with a fixed readout, on a development split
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
    p.add_argument("--repo", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--h5-file", required=True)
    p.add_argument("--fit-role", default="derivative_gate")
    p.add_argument("--eval-role", default="wp_validation")
    p.add_argument("--k-values", default="1,2,3,4,6,8,12,16,24,32,48,64")
    p.add_argument("--tail-weight", type=float, default=1.5)
    p.add_argument("--cache", default="outputs/cache")
    p.add_argument("--output", default="outputs/exp02_dimension_scan")
    return p.parse_args(argv)


def get_split(frozen, role, cache_dir):
    cached = Path(cache_dir) / f"orbitals_{role}.npz"
    if not cached.exists():
        print(f"  [{role}] encoding from HDF5 ...", flush=True)
        frozen.cache(role, cache_dir)
    return load_cached(cached)


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    frozen = FrozenNPOR(args.model_dir, args.h5_file, args.repo)
    fit = get_split(frozen, args.fit_role, args.cache)
    ev = get_split(frozen, args.eval_role, args.cache)
    bank = fit.Phi_raw.shape[1]
    ks = [k for k in (int(v) for v in args.k_values.split(",")) if 1 <= k <= bank]

    residual = pd.DataFrame(readouts.truncation_residual_curve(
        frozen.model, k_max=bank, tail_weight=0.0))
    residual_tail = pd.DataFrame(readouts.truncation_residual_curve(
        frozen.model, k_max=bank, tail_weight=args.tail_weight))
    residual["truncation_residual_tail_weighted"] = \
        residual_tail["truncation_residual"]
    residual.to_csv(out / "TABLE_truncation_residual.csv", index=False)

    rows = []
    for K in ks:
        prefix = np.arange(K)
        scores = {}
        slr, info = readouts.spectral_llr(frozen.model, ev.Phi_raw, selected=prefix,
                                          tail_weight=args.tail_weight)
        scores["spectral_llr_formula"] = slr
        scores["logistic_orbitals"] = readouts.logistic_on_orbitals(
            fit.Phi_raw, fit.y, ev.Phi_raw, prefix)
        if K >= 2:
            state_fit = fit.Phi_raw[:, prefix]
            state_ev = ev.Phi_raw[:, prefix]
            norm_fit = state_fit / np.maximum(
                np.linalg.norm(state_fit, axis=1, keepdims=True), 1e-12)
            norm_ev = state_ev / np.maximum(
                np.linalg.norm(state_ev, axis=1, keepdims=True), 1e-12)
            scores["calibrated_quadratic"] = readouts.calibrated_quadratic(
                norm_fit, fit.y, norm_ev)
            try:
                refit, _ = readouts.psd_refit(norm_fit, fit.y, norm_ev)
                scores["psd_refit"] = refit
            except Exception:                        # noqa: BLE001
                pass
        part = wp.table(ev.y, scores)
        part.insert(0, "K", K)
        part["truncation_residual"] = info["truncation_residual"]
        rows.append(part)
        print(f"  K={K:3d} residual={info['truncation_residual']:.4f}", flush=True)

    scan = pd.concat(rows, ignore_index=True)
    scan.to_csv(out / "TABLE_performance_vs_K.csv", index=False)

    chosen = int(np.asarray(frozen.model.selected_orbital_indices_).max() + 1)
    summary = {"selected_prefix_length": chosen, "orbital_bank": bank}
    for delta in (0.10, 0.05, 0.02, 0.01):
        below = residual.loc[residual["truncation_residual"] <= delta, "K"]
        summary[f"K_at_residual_{delta}"] = int(below.min()) if len(below) else None
    (out / "selection_summary.json").write_text(json.dumps(summary, indent=2),
                                                encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
