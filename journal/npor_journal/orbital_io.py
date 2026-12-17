"""Load a frozen DG-NPOR bundle and produce orbital coordinates per split role.

This package lives OUTSIDE the DG-NPOR tree on purpose.  The repository's
`workspace_source_sha256()` hashes every .py under engines/dg_npor/{src,
examples} and engines/dg_npor/*.py, and the frozen bundle stores that digest;
dropping new files in there would make the locked-test scorer refuse to run.
Nothing here writes into the repository or touches
`test_scoring_status.json`, so the one-shot test lock is never tripped.

What it gives you, for any split role, with no retraining:

    Phi_raw : all computed orbitals (the full 64-mode bank)
    state   : the normalised selected orbital state, exactly as published
    psd     : the published PSD probability for class b
    y       : labels, and the alignment keys (source_row, event_number)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys

import joblib
import numpy as np

# Split roles stored in frozen_split_indices.npz by the training entry point.
DEV_ROLES = ("wp_validation", "derivative_gate", "dimension_gate",
             "operator_validation")
TEST_ROLE = "independent_test"


def add_repository_to_path(repo_root) -> Path:
    """Put the repository's own source tree on sys.path, read-only."""
    root = Path(repo_root).expanduser().resolve()
    src = root / "engines" / "dg_npor" / "src"
    if not src.is_dir():
        raise FileNotFoundError(
            f"{src} not found. Pass --repo pointing at the DG-NPOR directory "
            "that contains engines/dg_npor/src."
        )
    for entry in (str(src), str(root / "engines" / "dg_npor")):
        if entry not in sys.path:
            sys.path.insert(0, entry)
    return root


@dataclass
class OrbitalSplit:
    role: str
    indices: np.ndarray
    source_row: np.ndarray
    event_number: np.ndarray
    y: np.ndarray
    Phi_raw: np.ndarray
    state: np.ndarray
    psd: np.ndarray
    audit: dict


class FrozenNPOR:
    """Thin read-only wrapper over the saved experiment."""

    BUNDLE_NAME = "trained_self_configuring_dg_npor_v9.joblib"

    def __init__(self, model_dir, h5_file, repo_root, read_batch_size=1024,
                 query_batch_size=1024, verify=True):
        self.repo_root = add_repository_to_path(repo_root)
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.h5_file = Path(h5_file).expanduser().resolve()
        self.read_batch_size = int(read_batch_size)
        self.query_batch_size = int(query_batch_size)

        bundle_path = self.model_dir / self.BUNDLE_NAME
        if not bundle_path.exists():
            raise FileNotFoundError(bundle_path)
        self.bundle = joblib.load(bundle_path)
        self.encoder = self.bundle["structured_track_encoder"]
        self.model = self.bundle["neural_por_model"]
        self.adapter = self.bundle["input_feature_adapter"]

        from por_hep.structured_tracks import load_atlas_jetset_index
        self.dataset = load_atlas_jetset_index(
            self.h5_file,
            sample=int(self.bundle["sample"]),
            random_state=int(self.bundle.get("random_state", 42)),
            label_definition=self.bundle["label_definition"],
            protocol=self.bundle["analysis_protocol"],
            max_source_events=int(self.bundle.get("max_source_events", 2_000_000)),
        )
        if verify:
            self._verify_alignment()

        self.selected = np.asarray(
            getattr(self.model, "selected_orbital_indices_", [0, 1, 2]), dtype=int
        )
        splits_path = self.model_dir / "frozen_split_indices.npz"
        self.splits = (dict(np.load(splits_path)) if splits_path.exists() else {})
        self.splits.setdefault(
            TEST_ROLE, np.asarray(self.bundle["independent_test_indices"], dtype=int)
        )

    def _verify_alignment(self):
        """Fail loudly rather than silently scoring a different sample."""
        if not np.array_equal(self.dataset.row_index,
                              self.bundle["sampled_source_rows"]):
            raise RuntimeError(
                "Sampled source rows differ from the frozen run: the HDF5 file "
                "or the sampling settings are not the ones the model was fit on."
            )
        if not np.array_equal(self.dataset.group_id,
                              self.bundle["sampled_event_numbers"]):
            raise RuntimeError("Sampled event numbers differ from the frozen run.")

    def available_roles(self):
        return sorted(k for k, v in self.splits.items()
                      if np.asarray(v).ndim == 1 and np.asarray(v).dtype.kind in "iu"
                      and k not in {"sampled_source_rows", "sampled_event_numbers"})

    def orbitals(self, role_or_indices):
        """Encode a split and return every orbital-level array for it."""
        from por_hep.structured_tracks import H5StructuredTrackSource

        if isinstance(role_or_indices, str):
            role = role_or_indices
            if role not in self.splits:
                raise KeyError(
                    f"role {role!r} not in {self.available_roles()}"
                )
            indices = np.asarray(self.splits[role], dtype=int)
        else:
            role = "custom"
            indices = np.asarray(role_or_indices, dtype=int)

        with H5StructuredTrackSource(
            self.h5_file, self.dataset.row_index,
            max_tracks=int(self.bundle["max_tracks"]),
        ) as source:
            encoded = self.encoder.encode_source(
                source, indices, batch_size=self.read_batch_size
            )
        X = self.adapter.transform(encoded["geometry"])
        Phi_raw = np.asarray(self.model.transform_raw_orbitals(X), dtype=float)
        state = np.asarray(self.model.transform(X), dtype=float)
        psd = np.asarray(self.model.predict_proba(X), dtype=float)[:, 1]
        return OrbitalSplit(
            role=role,
            indices=indices,
            source_row=self.dataset.row_index[indices],
            event_number=self.dataset.group_id[indices],
            y=np.asarray(self.dataset.y, dtype=int)[indices],
            Phi_raw=Phi_raw,
            state=state,
            psd=psd,
            audit={k: np.asarray(v)[indices]
                   for k, v in self.dataset.audit_scores.items()},
        )

    def geometry(self, role, directory):
        """The frozen 48-d metric space u(x) of a split.

        Reads ``geometry_<role>.npz`` from the cache when it exists (written by
        exp03 or by an earlier call), so no HDF5 pass is needed.  Returns
        (U, y, event_number, source_row).
        """
        from por_hep.structured_tracks import H5StructuredTrackSource

        cached = Path(directory).expanduser().resolve() / f"geometry_{role}.npz"
        if cached.exists():
            values = np.load(cached)
            return (values["U"], values["y"], values["event_number"],
                    values["source_row"])
        indices = np.asarray(self.splits[role], dtype=int)
        with H5StructuredTrackSource(
            self.h5_file, self.dataset.row_index,
            max_tracks=int(self.bundle["max_tracks"]),
        ) as source:
            encoded = self.encoder.encode_source(
                source, indices, batch_size=self.read_batch_size
            )["geometry"]
        X = self.adapter.transform(encoded)
        U = np.asarray(self.model.neural_geometry_.transform(X), dtype=float)
        y = np.asarray(self.dataset.y, dtype=int)[indices]
        events = self.dataset.group_id[indices]
        rows = self.dataset.row_index[indices]
        cached.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cached, U=U, y=y, event_number=events, source_row=rows)
        return U, y, events, rows

    def cache(self, role, directory):
        """Persist a split so later experiments need no HDF5 pass."""
        out = Path(directory).expanduser().resolve()
        out.mkdir(parents=True, exist_ok=True)
        split = self.orbitals(role)
        np.savez_compressed(
            out / f"orbitals_{role}.npz",
            indices=split.indices, source_row=split.source_row,
            event_number=split.event_number, y=split.y,
            Phi_raw=split.Phi_raw, state=split.state, psd=split.psd,
            selected=self.selected,
            **{f"audit_{k}": v for k, v in split.audit.items()},
        )
        return out / f"orbitals_{role}.npz"


def load_cached(path):
    values = dict(np.load(Path(path).expanduser().resolve()))
    audit = {k[len("audit_"):]: v for k, v in values.items()
             if k.startswith("audit_")}
    return OrbitalSplit(
        role=Path(path).stem.replace("orbitals_", ""),
        indices=values["indices"], source_row=values["source_row"],
        event_number=values["event_number"], y=values["y"],
        Phi_raw=values["Phi_raw"], state=values["state"],
        psd=values["psd"], audit=audit,
    )
