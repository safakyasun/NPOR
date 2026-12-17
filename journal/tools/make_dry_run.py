#!/usr/bin/env python3
"""
Build a SYNTHETIC JetSet-schema file and a matching frozen bundle, so the
experiment scripts can be validated before they are pointed at real data.

The repository rejects synthetic HDF5 files in its production integrity check,
on purpose.  This harness therefore assembles the objects directly, the same
way verification/test_paper.py does, and writes a bundle in the expected
format.  Nothing it produces is an ATLAS result: the b/light structure is
invented, and the numbers are only there to prove the plumbing works.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import joblib
import numpy as np


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True)
    p.add_argument("--output", default="outputs/dry_run")
    p.add_argument("--n-jets", type=int, default=1200)
    p.add_argument("--max-tracks", type=int, default=8)
    p.add_argument("--orbital-bank", type=int, default=12)
    p.add_argument("--seed", type=int, default=7)
    return p.parse_args(argv)


def write_synthetic_h5(path, n, max_tracks, seed, required):
    """A jet-shaped file with invented but structured b/light differences."""
    rng = np.random.RandomState(seed)
    events = np.arange(n)
    y = (events % 2 == 0).astype(int)
    rng.shuffle(y)

    jet_fields = sorted(required["jets"])
    jets = np.zeros(n, dtype=[(k, "i8" if k == "eventNumber" else "f4")
                              for k in jet_fields])
    jets["eventNumber"] = events
    jets["HadronConeExclTruthLabelID"] = 5 * y
    jets["pt_btagJes"] = 20000 + rng.uniform(0, 230000, n)
    jets["eta_btagJes"] = rng.uniform(-2.4, 2.4, n)
    for prefix, strength in (("GN2v01", 2.0), ("DL1dv01", 1.5)):
        prob = 1 / (1 + np.exp(-(strength * (2 * y - 1) + rng.normal(size=n))))
        jets[prefix + "_pb"] = prob
        jets[prefix + "_pc"] = (1 - prob) * 0.2
        if prefix == "GN2v01":
            jets[prefix + "_pu"] = (1 - prob) * 0.7
            jets[prefix + "_ptau"] = (1 - prob) * 0.1
        else:
            jets[prefix + "_pu"] = (1 - prob) * 0.8

    track_fields = sorted(required["tracks"])
    tracks = np.zeros((n, 40), dtype=[(k, "?" if k == "valid" else "f4")
                                      for k in track_fields])
    n_valid = np.clip(rng.poisson(4 + 2 * y) + 2, 2, max_tracks)
    for i in range(n):
        tracks["valid"][i, :n_valid[i]] = True
    # a b-hadron-like decay length drives the displacement observables
    decay = np.where(y == 1, rng.exponential(1.0, n), 0.0)
    for name in required["tracks"] - {"valid"}:
        tracks[name][:, :max_tracks] = rng.uniform(0.01, 1.0, (n, max_tracks))
    for name, scale in (("lifetimeSignedD0Significance", 3.0),
                        ("lifetimeSignedZ0SinThetaSignificance", 2.0),
                        ("d0", 0.4), ("z0SinTheta", 0.3)):
        if name in required["tracks"]:
            tracks[name][:, :max_tracks] += (
                scale * decay[:, None] * rng.uniform(0.5, 1.5, (n, max_tracks)))
    with h5py.File(path, "w") as handle:
        handle.create_dataset("jets", data=jets, chunks=(min(64, n),))
        handle.create_dataset("tracks", data=tracks, chunks=(min(64, n), 40))
        handle.create_dataset("eventwise", data=np.zeros(n))
        handle.create_dataset("truth_hadrons", data=np.zeros(n))
    return events, y


def main(argv=None):
    args = parse_args(argv)
    repo = Path(args.repo).expanduser().resolve()
    sys.path.insert(0, str(repo / "engines" / "dg_npor" / "src"))
    sys.path.insert(0, str(repo / "engines" / "dg_npor"))

    from por_hep.atlas_jetset import _required_schema, file_adler32
    from por_hep.structured_tracks import H5StructuredTrackSource, IdentityFeatureMap
    from por_hep.self_configuring_geometry import PhysicsConstrainedGatedTrackGeometry
    from por_core.estimator_derivative_gated import DerivativeGatedNeuralPOR
    from por_core.neural_geometry import NeuralGeometryMap
    from por_core.readout import StructuredOrbitalMeasurement
    from sklearn.preprocessing import LabelEncoder

    out = Path(args.output).expanduser().resolve()
    model_dir = out / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    h5_path = out / "SYNTHETIC_NOT_ATLAS.h5"

    required = _required_schema("HadronConeExclTruthLabelID")
    n = int(args.n_jets)
    events, y = write_synthetic_h5(h5_path, n, args.max_tracks, args.seed, required)
    source_rows = np.arange(n)

    remainder = events % 10
    base = np.flatnonzero(remainder < 6)
    dimension = np.flatnonzero(remainder == 8)
    splits = {
        "sampled_source_rows": source_rows, "sampled_event_numbers": events,
        "base": base,
        "operator_validation": np.flatnonzero(np.isin(remainder, [6, 7])),
        "dimension_gate": dimension,
        "derivative_gate": dimension[::2], "wp_validation": dimension[1::2],
        "independent_test": np.flatnonzero(remainder == 9),
        "encoder_train": base[: int(0.7 * len(base))],
        "encoder_early_stop": base[int(0.7 * len(base)):int(0.85 * len(base))],
        "architecture_validation": base[int(0.85 * len(base)):],
    }
    np.savez_compressed(model_dir / "frozen_split_indices.npz", **splits)

    geometry_dimension = 8
    encoder = PhysicsConstrainedGatedTrackGeometry(
        hidden_dimension=12, geometry_dimension=geometry_dimension,
        max_tracks=args.max_tracks, graph_neighbors=3, sequential_steps=1,
        max_epochs=6, patience=3, batch_size=64, random_state=args.seed)
    model = DerivativeGatedNeuralPOR(
        n_neighbors=12, scale_neighbor=6, query_batch_size=256,
        denominator_floor=1e-12)
    adapter = IdentityFeatureMap(geometry_dimension)

    bank = int(args.orbital_bank)
    with H5StructuredTrackSource(h5_path, source_rows,
                                 max_tracks=args.max_tracks) as source:
        encoder.fit(source, splits["encoder_train"], y[splits["encoder_train"]],
                    splits["encoder_early_stop"], y[splits["encoder_early_stop"]])
        encoded_base = encoder.encode_source(source, base, batch_size=128)["geometry"]
        model.neural_geometry_ = NeuralGeometryMap(
            max_epochs=40, patience=8, architecture="standard", batch_size=64,
            random_state=args.seed).fit(encoded_base, y[base])
        metric = model.neural_geometry_.transform(encoded_base)
        n_landmark = min(len(base), 400)
        graph_base = model._prepare_base(metric[:n_landmark], y[base[:n_landmark]])
        model.core_ = model._fit_operator(graph_base, 0.1, bank)
        model.candidate_bank_k_ = bank
        model.required_orbital_bank_ = bank
        model.selected_orbital_indices_ = np.array([0, 1, 2])
        model.selected_k_ = 3
        model.label_encoder_ = LabelEncoder().fit([0, 1])
        measurement = splits["operator_validation"]
        model.measurement_training_indices_ = measurement
        encoded_fit = encoder.encode_source(source, measurement,
                                            batch_size=128)["geometry"]
        model.A_train_ = model.transform(adapter.transform(encoded_fit))
        model.y_train_encoded_ = y[measurement]
        model.measurement_ = StructuredOrbitalMeasurement(
            max_iter=400, n_restarts=2, random_state=args.seed
        ).fit(model.A_train_, y[measurement])

    bundle = {
        "sampled_source_rows": source_rows, "sampled_event_numbers": events,
        "neural_por_model": model, "structured_track_encoder": encoder,
        "input_feature_adapter": adapter,
        "independent_test_indices": splits["independent_test"],
        "analysis_protocol": "paper-ttbar", "label_definition": "cone",
        "label_field": "HadronConeExclTruthLabelID", "dataset_tier": "small",
        "method_resolved_before_test": True, "sample": n,
        "max_tracks": args.max_tracks, "random_state": args.seed,
        "max_source_events": 2_000_000,
        "official_file_name": h5_path.name,
        "official_file_size": h5_path.stat().st_size,
        "official_file_adler32": file_adler32(h5_path),
        "selected_architecture": {"name": "SYNTHETIC_DRY_RUN_NOT_ATLAS"},
        "SYNTHETIC_DRY_RUN": True,
    }
    joblib.dump(bundle, model_dir / "trained_self_configuring_dg_npor_v9.joblib")
    print("dry-run bundle written")
    print(f"  --model-dir {model_dir}")
    print(f"  --h5-file   {h5_path}")
    print(f"  jets {n}, landmarks {n_landmark}, orbital bank {bank}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
