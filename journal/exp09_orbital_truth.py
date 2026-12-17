#!/usr/bin/env python3
"""
Experiment 9 - what physics do the orbitals carry?  In particular: what does
orbital 1 add to orbital 2 in light jets?

Truth information is read for the evaluation jets ONLY to interpret the
frozen orbitals; nothing is trained on it.

Per jet (from the HDF5 file, rows given by the cached source_row):
  jets          : pt, eta, PartonTruthLabelID (gluon vs light quark),
                  HadronConeExclExtendedTruthLabelID
  tracks        : number of valid tracks and, by ftagTruthOriginLabel,
                  counts of tracks from B, BC, C, tau, primary, fake,
                  pile-up and other secondaries (K0s / Lambda decays,
                  conversions, material interactions)
  truth_hadrons : leading b-hadron Lxy and pT fraction (b jets)

Outputs, separately for b and light jets:
  - Spearman correlation of orbital 1, orbital 2 and of the part of orbital 1
    not explained by orbital 2 (rank residual) with every truth quantity;
  - mean orbital values in bins of the most correlated quantities.

The origin label mapping follows the ATLAS flavour-tagging convention and is
recorded in the output together with the raw label counts, so it can be
checked.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from npor_journal.orbital_io import load_cached

ORIGIN = {0: "pileup", 1: "fake", 2: "primary", 3: "fromB", 4: "fromBC",
          5: "fromC", 6: "fromTau", 7: "otherSecondary"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--h5-file", required=True)
    p.add_argument("--eval-role", default="wp_validation")
    p.add_argument("--cache", default="outputs/cache")
    p.add_argument("--output", default="outputs/exp09_orbital_truth")
    return p.parse_args(argv)


def read_rows(dataset, rows, fields):
    """Read selected fields for arbitrary rows, in the original row order."""
    order = np.argsort(rows)
    sorted_rows = rows[order]
    present = [f for f in fields if f in dataset.dtype.names]
    data = {}
    if not present:
        return data
    chunk = 4096
    parts = {f: [] for f in present}
    for start in range(0, len(sorted_rows), chunk):
        block = sorted_rows[start:start + chunk]
        values = dataset.fields(present)[block] if len(present) > 1 else \
            {present[0]: dataset.fields(present[0])[block]}
        for f in present:
            parts[f].append(np.asarray(values[f]))
    inverse = np.empty_like(order); inverse[order] = np.arange(len(order))
    for f in present:
        data[f] = np.concatenate(parts[f])[inverse]
    return data


def is_b_hadron(pdg):
    a = np.abs(pdg)
    return ((a // 100) % 10 == 5) | ((a // 1000) % 10 == 5)


def truth_frame(h5_file, rows, y):
    """Truth quantities per jet, in the order of `rows` (read only to interpret)."""
    with h5py.File(h5_file, "r") as f:
        jets = read_rows(f["jets"], rows, ["pt", "eta", "PartonTruthLabelID",
                                           "HadronConeExclExtendedTruthLabelID"])
        trk = read_rows(f["tracks"], rows, ["valid", "ftagTruthOriginLabel", "pt"])
        hadr = read_rows(f["truth_hadrons"], rows, ["valid", "pdgId", "pt", "Lxy"]) \
            if "truth_hadrons" in f else {}
    frame = pd.DataFrame({"y": np.asarray(y, int)})
    frame["jet_pt_GeV"] = jets.get("pt", np.full(len(y), np.nan)) / 1000.0
    frame["abs_eta"] = np.abs(jets.get("eta", np.full(len(y), np.nan)))
    if "PartonTruthLabelID" in jets:
        frame["is_gluon"] = (jets["PartonTruthLabelID"] == 21).astype(float)
    raw_counts = {}
    if "valid" in trk:
        valid = trk["valid"].astype(bool)
        frame["n_tracks"] = valid.sum(axis=1)
        if "ftagTruthOriginLabel" in trk:
            origin = np.where(valid, trk["ftagTruthOriginLabel"], -1)
            labels, counts = np.unique(origin[valid], return_counts=True)
            raw_counts = {int(l): int(c) for l, c in zip(labels, counts)}
            for code, name in ORIGIN.items():
                frame[f"n_{name}"] = (origin == code).sum(axis=1)
            frame["n_heavy_flavour"] = frame[["n_fromB", "n_fromBC", "n_fromC"]].sum(axis=1)
    if hadr and "valid" in hadr:
        hv = hadr["valid"].astype(bool) & is_b_hadron(hadr["pdgId"])
        hpt = np.where(hv, hadr["pt"], -np.inf)
        lead = np.argmax(hpt, axis=1)
        has_b = hv.any(axis=1)
        pick = lambda a: np.where(has_b, a[np.arange(len(a)), lead], np.nan)
        frame["b_hadron_Lxy_mm"] = pick(hadr["Lxy"])
        frame["b_hadron_pt_fraction"] = pick(hadr["pt"]) / np.where(
            frame["jet_pt_GeV"] > 0, frame["jet_pt_GeV"] * 1000.0, np.nan)
    return frame, raw_counts


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    cached = load_cached(Path(args.cache) / f"orbitals_{args.eval_role}.npz")
    rows = np.asarray(cached.source_row, dtype=np.int64)
    y = np.asarray(cached.y, int)
    phi = np.asarray(cached.Phi_raw, float)

    truth, raw_counts = truth_frame(args.h5_file, rows, y)
    frame = pd.DataFrame({"y": y, "orbital1": phi[:, 0], "orbital2": phi[:, 1]})
    if phi.shape[1] > 2:
        frame["orbital3"] = phi[:, 2]
    for col in truth.columns:
        if col != "y":
            frame[col] = truth[col].to_numpy()
    truth_cols = [c for c in frame.columns
                  if c not in ("y", "orbital1", "orbital2", "orbital3")]
    results = {}
    for label, mask in (("b_jets", frame["y"] == 1), ("light_jets", frame["y"] == 0)):
        sub = frame[mask]
        r1, r2 = rankdata(sub["orbital1"]), rankdata(sub["orbital2"])
        slope = np.polyfit(r2, r1, 1)
        residual = r1 - np.polyval(slope, r2)          # part of orbital 1 not in orbital 2
        table = []
        for col in truth_cols:
            v = sub[col].to_numpy(float)
            ok = np.isfinite(v)
            if ok.sum() < 20 or np.nanstd(v[ok]) == 0:
                continue
            table.append({
                "quantity": col, "n": int(ok.sum()), "mean": float(np.nanmean(v)),
                "rho_orbital1": spearmanr(sub["orbital1"][ok], v[ok]).correlation,
                "rho_orbital2": spearmanr(sub["orbital2"][ok], v[ok]).correlation,
                "rho_orbital1_not_in_2": spearmanr(residual[ok], v[ok]).correlation,
            })
        table = pd.DataFrame(table, columns=["quantity", "n", "mean", "rho_orbital1",
                                             "rho_orbital2", "rho_orbital1_not_in_2"])
        table = table.sort_values("rho_orbital1_not_in_2", key=np.abs, ascending=False)
        table.to_csv(out / f"TABLE_truth_correlations_{label}.csv", index=False)
        results[label] = table
        # binned profiles for the three quantities most tied to the residual
        profiles = []
        for col in table["quantity"].head(3):
            v = sub[col].to_numpy(float)
            edges = np.unique(np.nanquantile(v, np.linspace(0, 1, 11)))
            if len(edges) < 3:
                edges = np.unique(v[np.isfinite(v)])
            bins = np.digitize(v, edges[1:-1]) if len(edges) > 2 else np.zeros(len(v), int)
            for b in np.unique(bins):
                sel = bins == b
                profiles.append({"quantity": col, "bin": int(b),
                                 "value_mean": float(np.nanmean(v[sel])), "n": int(sel.sum()),
                                 "orbital1_mean": float(sub["orbital1"].to_numpy()[sel].mean()),
                                 "orbital2_mean": float(sub["orbital2"].to_numpy()[sel].mean()),
                                 "residual_mean": float(residual[sel].mean() / len(sub))})
        pd.DataFrame(profiles).to_csv(out / f"TABLE_profiles_{label}.csv", index=False)

    meta = {"origin_label_mapping": ORIGIN, "raw_origin_label_counts": raw_counts,
            "jets": int(len(frame)), "b_jets": int((frame.y == 1).sum()),
            "light_jets": int((frame.y == 0).sum())}
    (out / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    for label, table in results.items():
        print(f"\n{label}: Spearman with truth (sorted by what orbital 1 adds)")
        print(table.to_string(index=False, float_format=lambda v: f"{v:+.3f}"))
    print(json.dumps(meta, indent=2))
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
