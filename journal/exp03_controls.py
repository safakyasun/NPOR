#!/usr/bin/env python3
"""
Experiment 3 - the controls the paper itself asks for.

Section 4 states two of them explicitly:
  "The bottleneck uses bounded tanh coordinates to match the bounded NPOR
   state; an unconstrained linear bottleneck may be a stronger control."
  "a fair comparison with an explicit three-observable description would train
   the same readout on established high level variables (impact parameter
   significances, secondary vertex mass and decay length)."

and the limitations section asks for paired readouts, which means PSD on the
bottleneck as well as logistic on the orbitals.

Everything here shares the frozen geometry u(x) and the same fitting split, so
the comparison is at equal dimension and equal training budget.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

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
    p.add_argument("--dimension", type=int, default=None,
                   help="control dimension; defaults to the selected K")
    p.add_argument("--skip-observables", action="store_true",
                   help="skip the high-level observable baseline (needs HDF5 reads)")
    p.add_argument("--cache", default="outputs/cache")
    p.add_argument("--output", default="outputs/exp03_controls")
    return p.parse_args(argv)


def geometry_of(frozen, role, cache_dir):
    """The frozen 48-d metric space u(x) for a split, cached alongside orbitals."""
    from por_hep.structured_tracks import H5StructuredTrackSource
    cached = Path(cache_dir) / f"geometry_{role}.npz"
    if cached.exists():
        values = np.load(cached)
        return values["U"], values["y"], values["event_number"], values["source_row"]
    indices = np.asarray(frozen.splits[role], dtype=int)
    with H5StructuredTrackSource(frozen.h5_file, frozen.dataset.row_index,
                                 max_tracks=int(frozen.bundle["max_tracks"])) as src:
        encoded = frozen.encoder.encode_source(
            src, indices, batch_size=frozen.read_batch_size)["geometry"]
    X = frozen.adapter.transform(encoded)
    U = np.asarray(frozen.model.neural_geometry_.transform(X), dtype=float)
    y = np.asarray(frozen.dataset.y, dtype=int)[indices]
    cached.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cached, U=U, y=y,
                        event_number=frozen.dataset.group_id[indices],
                        source_row=frozen.dataset.row_index[indices])
    return U, y, frozen.dataset.group_id[indices], frozen.dataset.row_index[indices]


def linear_bottleneck(U_fit, y_fit, U_eval, dimension, seed=0):
    """Unconstrained linear K-d bottleneck: supervised directions, no tanh.

    Fisher direction plus the leading within-space principal directions, which
    is the strongest linear K-d summary available without fitting a network.
    """
    scaler = StandardScaler().fit(U_fit)
    A = scaler.transform(U_fit)
    B = scaler.transform(U_eval)
    fisher = LogisticRegression(max_iter=8000).fit(A, y_fit).coef_.ravel()
    fisher = fisher / max(np.linalg.norm(fisher), 1e-12)
    basis = [fisher]
    residual = A - np.outer(A @ fisher, fisher)
    if dimension > 1:
        extra = PCA(n_components=dimension - 1, random_state=seed).fit(residual)
        basis.extend(list(extra.components_))
    W = np.vstack(basis)
    return A @ W.T, B @ W.T


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    frozen = FrozenNPOR(args.model_dir, args.h5_file, args.repo)
    K = int(args.dimension or (np.asarray(frozen.selected).max() + 1))

    fit = load_cached(frozen.cache(args.fit_role, args.cache))
    ev = load_cached(frozen.cache(args.eval_role, args.cache))
    U_fit, y_fit, _, row_fit = geometry_of(frozen, args.fit_role, args.cache)
    U_ev, y_ev, ev_events, row_ev = geometry_of(frozen, args.eval_role, args.cache)
    if not np.array_equal(y_fit, fit.y) or not np.array_equal(y_ev, ev.y):
        raise RuntimeError("Geometry and orbital caches disagree on labels.")

    sel = np.asarray(frozen.selected, dtype=int)
    scores = {"npor_psd_published": ev.psd}
    scores["npor_orbitals_logistic"] = readouts.logistic_on_orbitals(
        fit.Phi_raw, fit.y, ev.Phi_raw, sel)
    scores["npor_spectral_llr_formula"] = readouts.spectral_llr(
        frozen.model, ev.Phi_raw, tail_weight=1.5)[0]

    bn_fit, bn_ev = linear_bottleneck(U_fit, y_fit, U_ev, K)
    scaler = StandardScaler().fit(bn_fit)
    scores[f"linear_bottleneck_{K}d_logistic"] = LogisticRegression(
        max_iter=8000).fit(scaler.transform(bn_fit), y_fit
                           ).predict_proba(scaler.transform(bn_ev))[:, 1]
    unit_fit = bn_fit / np.maximum(np.linalg.norm(bn_fit, axis=1, keepdims=True), 1e-12)
    unit_ev = bn_ev / np.maximum(np.linalg.norm(bn_ev, axis=1, keepdims=True), 1e-12)
    try:
        refit, _ = readouts.psd_refit(unit_fit, y_fit, unit_ev)
        scores[f"linear_bottleneck_{K}d_PSD_cross_readout"] = refit
    except Exception as error:                       # noqa: BLE001
        print(f"  PSD on bottleneck skipped: {error}")

    pca = PCA(n_components=K, random_state=0).fit(U_fit)
    scaler = StandardScaler().fit(pca.transform(U_fit))
    scores[f"pca_{K}d_logistic"] = LogisticRegression(max_iter=8000).fit(
        scaler.transform(pca.transform(U_fit)), y_fit
    ).predict_proba(scaler.transform(pca.transform(U_ev)))[:, 1]

    scaler = StandardScaler().fit(U_fit)
    scores["direct_logistic_full_geometry"] = LogisticRegression(
        max_iter=8000).fit(scaler.transform(U_fit), y_fit
                           ).predict_proba(scaler.transform(U_ev))[:, 1]

    notes = {}
    if not args.skip_observables:
        sys.path.insert(0, str(Path(args.repo).expanduser().resolve()
                               / "engines" / "paper" / "src"))
        try:
            from jetset_litcomp.orbital_analysis import reconstructed_feature_summaries
            max_tracks = int(frozen.bundle["max_tracks"])
            frames = {}
            for tag, split, rows in (("fit", fit, row_fit), ("eval", ev, row_ev)):
                reference = pd.DataFrame({
                    "source_row": rows,
                    "event_number": (fit.event_number if tag == "fit"
                                     else ev.event_number),
                    "y_true_light0_b1": split.y,
                })
                frames[tag] = reconstructed_feature_summaries(
                    frozen.h5_file, reference, max_tracks=max_tracks)
            drop = ["source_row", "event_number", "y_true_light0_b1"]
            columns = [c for c in frames["fit"].columns if c not in drop]
            # the traditional description: displacement significances, the
            # track-count proxy, and the vertex-like spread summaries
            wanted = [c for c in columns if any(
                key in c.lower() for key in
                ("d0significance", "z0sinthetasignificance", "n_tracks",
                 "numberoftracks", "multiplicity"))] or columns[:6]
            notes["observable_baseline_columns"] = wanted
            A = frames["fit"][wanted].to_numpy(float)
            B = frames["eval"][wanted].to_numpy(float)
            scaler = StandardScaler().fit(A)
            scores["high_level_observables_logistic"] = LogisticRegression(
                max_iter=8000).fit(scaler.transform(A), fit.y
                                   ).predict_proba(scaler.transform(B))[:, 1]
        except Exception as error:                   # noqa: BLE001
            notes["observable_baseline"] = f"skipped: {error}"
            print(f"  observable baseline skipped: {error}")

    table = wp.table(ev.y, scores)
    table.insert(1, "dimension_note", f"controls at K={K}")
    table.to_csv(out / "TABLE_equal_dimension_controls.csv", index=False)
    (out / "notes.json").write_text(json.dumps(notes, indent=2, default=str),
                                    encoding="utf-8")
    cols = ["method", "auc"] + [c for c in table.columns
                                if c.startswith("R") and c[1:].isdigit()]
    print("\n" + table[cols].to_string(index=False,
                                       float_format=lambda v: f"{v:.4f}"))
    print(f"\nwritten to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
