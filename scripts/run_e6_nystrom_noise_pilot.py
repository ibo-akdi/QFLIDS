"""Run the authorized, fixed-split E6 seed-42 circuit-noise pilot."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.e6_nystrom import (effective_rank, overlap_outcome_distributions,
                            readout_likelihood)
from src.quantum_kernel import NISQNoiseConfig


SOURCE = ROOT / "results/e4_aggregation_multiseed_seed42_123_2026_20261020/seed_42"
OUT = Path(os.environ.get(
    "QFL_E6_OUTPUT_DIR",
    str(ROOT / "results/e6_nystrom_circuit_noise_seed42_20261021_final"),
))
LEVELS = [0.0, 0.001, 0.01, 0.05, 0.1]
CS = [0.1, 1.0, 5.0, 10.0]


def sha256_array(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.shape).encode())
    h.update(a.dtype.str.encode())
    h.update(a.tobytes())
    return h.hexdigest()


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing E6 output: {OUT}")
    archive = SOURCE / "fixed_splits_and_map.npz"
    manifest_path = SOURCE / "seed_manifest.json"
    if not archive.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("Fixed E4 seed-42 split/map artifacts are missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("sizes") != [600, 1000, 5000] or manifest.get("seed") != 42:
        raise ValueError("Source archive does not match the authorized E6 data protocol")
    OUT.mkdir(parents=True)
    z = np.load(archive)
    Xtr, ytr = z["Ztr"], z["ytr"]
    Xv, yv = z["Zv"], z["yv"]
    Xte, yte = z["Zte"], z["yte"]
    landmarks = z["landmarks"]
    names = [str(x) for x in z["names"]]
    if (len(Xtr), len(Xv), len(Xte), len(landmarks)) != (600, 1000, 5000, 16):
        raise ValueError("Unexpected fixed split or landmark dimensions")
    if not np.array_equal(ytr, z["ytr"]) or not np.array_equal(yte, z["yte"]):
        raise ValueError("Fixed training/test labels failed identity check")

    precompute_started = time.perf_counter()
    # The supported readout channel acts only at measurement. Cache exact
    # analytic outcome distributions once, then apply each p to those outputs.
    Dtr_f, Dtr_r = overlap_outcome_distributions(Xtr, landmarks)
    Dv_f, Dv_r = overlap_outcome_distributions(Xv, landmarks)
    Dte_f, Dte_r = overlap_outcome_distributions(Xte, landmarks)
    Dmm_f, Dmm_r = overlap_outcome_distributions(landmarks, landmarks)
    shared_precompute_sec = time.perf_counter() - precompute_started
    rows, details = [], {}
    clean_gram = None
    for p in LEVELS:
        started = time.perf_counter()
        noise_cfg = NISQNoiseConfig(
            p_depolarizing=0.0, p_phase_damping=0.0,
            p_amplitude_damping=0.0, p_readout_error=p,
            n_shots=0, seed=42,
        )
        likelihood = readout_likelihood(noise_cfg.p_readout_error)
        # The physical channel is a symmetric bit-flip confusion channel at
        # measurement. Direction averaging yields a symmetric fidelity kernel.
        Kmm_forward = np.einsum("ijb,b->ij", Dmm_f, likelihood)
        Kmm_reverse = np.einsum("ijb,b->ij", Dmm_r, likelihood)
        symmetry_error = float(np.max(np.abs(Kmm_forward - Kmm_reverse)))
        Kmm = (Kmm_forward + Kmm_reverse) * 0.5
        Kmm = (Kmm + Kmm.T) * 0.5
        eigvals, eigvecs = np.linalg.eigh(Kmm)
        threshold = max(1e-10, 1e-8 * max(float(eigvals[-1]), 0.0))
        retained = eigvals > threshold
        if not retained.any():
            raise ValueError(f"No positive Nyström landmark eigenvalues at p={p}")
        transform = (eigvecs[:, retained] / np.sqrt(eigvals[retained])) @ eigvecs[:, retained].T
        Ktrm = np.einsum("ijb,b->ij", (Dtr_f + Dtr_r) * 0.5, likelihood)
        Kvm = np.einsum("ijb,b->ij", (Dv_f + Dv_r) * 0.5, likelihood)
        Ktem = np.einsum("ijb,b->ij", (Dte_f + Dte_r) * 0.5, likelihood)
        Ftr, Fv, Fte = Ktrm @ transform, Kvm @ transform, Ktem @ transform
        physical_label = (
            "analytic exact four-qubit overlap outcome distribution; independent "
            "symmetric bit-flip readout channel applied at measurement with "
            "probability p per measured bit; no gate noise or finite-shot sampling"
        )
        Gtr = Ftr @ Ftr.T
        Gv = Fv @ Ftr.T
        Gte = Fte @ Ftr.T
        if not all(np.isfinite(x).all() for x in (Ftr, Fv, Fte, Gtr, Gv, Gte)):
            raise FloatingPointError(f"Non-finite Nyström values at p={p}")

        # Bounded training-only approximation diagnostic (no test examples).
        diag_idx = np.random.default_rng(42).choice(len(Xtr), 64, replace=False)
        Xdiag = Xtr[diag_idx]
        Ddiag_f, Ddiag_r = overlap_outcome_distributions(Xdiag, Xdiag)
        Kdiag = np.einsum("ijb,b->ij", (Ddiag_f + Ddiag_r) * 0.5, likelihood)
        Kdiag = (Kdiag + Kdiag.T) * 0.5
        Gdiag = Gtr[np.ix_(diag_idx, diag_idx)]
        approx_rel_error = float(np.linalg.norm(Kdiag - Gdiag, "fro") /
                                 max(np.linalg.norm(Kdiag, "fro"), 1e-12))

        # Tune the fixed, small C set only on validation Macro-F1; evaluate
        # test exactly once after this choice for each noise condition.
        val_scores = []
        for C in CS:
            candidate = SVC(kernel="precomputed", C=C, class_weight="balanced",
                            decision_function_shape="ovr", random_state=42)
            candidate.fit(Gtr, ytr)
            val_pred = candidate.predict(Gv)
            val_scores.append({"C": C, "validation_macro_f1": float(
                f1_score(yv, val_pred, average="macro", zero_division=0))})
        best = max(val_scores, key=lambda item: (item["validation_macro_f1"], -item["C"]))
        model = SVC(kernel="precomputed", C=best["C"], class_weight="balanced",
                    decision_function_shape="ovr", random_state=42)
        model.fit(Gtr, ytr)
        pred = model.predict(Gte)
        labels = np.arange(len(names))
        cm = confusion_matrix(yte, pred, labels=labels)
        report = classification_report(yte, pred, labels=labels, target_names=names,
                                       output_dict=True, zero_division=0)
        eigen = np.linalg.eigvalsh((Gtr + Gtr.T) * 0.5)
        within, between = [], []
        for i in range(len(ytr)):
            for j in range(i + 1, len(ytr)):
                (within if ytr[i] == ytr[j] else between).append(Gtr[i, j])
        similarity = {
            "within_class_mean": float(np.mean(within)),
            "between_class_mean": float(np.mean(between)),
            "within_minus_between": float(np.mean(within) - np.mean(between)),
        }
        if clean_gram is None:
            clean_gram = Gtr.copy()
        kernel_similarity = float(np.sum(clean_gram * Gtr) /
                                  max(np.linalg.norm(clean_gram, "fro") *
                                      np.linalg.norm(Gtr, "fro"), 1e-12))
        elapsed = time.perf_counter() - started
        row = {
            "p_readout_error": p,
            "accuracy": float(accuracy_score(yte, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(yte, pred)),
            "macro_f1": float(f1_score(yte, pred, average="macro", zero_division=0)),
            "validation_macro_f1_selected": best["validation_macro_f1"],
            "selected_C": best["C"],
            "predicted_class_count": int(np.unique(pred).size),
            "predicted_class_support": json.dumps({names[i]: int(np.sum(pred == i))
                                                   for i in labels}, ensure_ascii=False),
            "confusion_matrix": json.dumps(cm.tolist()),
            "per_class": json.dumps({name: {k: report[name][k] for k in
                ("precision", "recall", "f1-score", "support")} for name in names},
                ensure_ascii=False),
            "kernel_directional_asymmetry_Kmm": symmetry_error,
            "kernel_diagonal_min_Kmm": float(np.diag(Kmm).min()),
            "kernel_diagonal_max_Kmm": float(np.diag(Kmm).max()),
            "kernel_min_eigenvalue_Kmm": float(eigvals[0]),
            "kernel_max_eigenvalue_Kmm": float(eigvals[-1]),
            "kernel_negative_eigenvalue_count_Kmm": int(np.sum(eigvals < -threshold)),
            "nystrom_retained_rank": int(retained.sum()),
            "train_gram_min_eigenvalue": float(eigen[0]),
            "train_gram_max_eigenvalue": float(eigen[-1]),
            "train_gram_negative_eigenvalue_count": int(np.sum(eigen < -1e-8)),
            "landmark_eigenvalues": json.dumps(eigvals.tolist()),
            "train_gram_eigenvalues": json.dumps(eigen.tolist()),
            "train_gram_effective_rank": effective_rank(Gtr),
            "kernel_similarity_to_ideal": kernel_similarity,
            "training_subset_relative_frobenius_approximation_error": approx_rel_error,
            **similarity,
            "runtime_sec": elapsed + shared_precompute_sec / len(LEVELS),
            "scenario_postprocessing_sec": elapsed,
            "shared_outcome_distribution_precompute_sec": shared_precompute_sec,
            "train_nystrom_bytes": int(Ftr.nbytes),
            "validation_nystrom_bytes": int(Fv.nbytes),
            "test_nystrom_bytes": int(Fte.nbytes),
            "kernel_model": "central Nyström feature map + precomputed linear Gram SVC",
            "noise_model": physical_label,
        }
        rows.append(row)
        details[str(p)] = {"validation_C_sweep": val_scores,
                           "selected_C": best["C"],
                           "noise_config": noise_cfg.to_dict(),
                           "landmark_transform": transform.tolist(),
                           "K_mm": Kmm.tolist(),
                           "landmark_eigenvalues": eigvals.tolist(),
                           "train_approximate_gram_eigenvalues": eigen.tolist(),
                           "train_gram_effective_rank": effective_rank(Gtr),
                           "raw_directional_symmetry_error_Kmm": symmetry_error,
                           "training_subset_relative_frobenius_approximation_error": approx_rel_error,
                           "confusion_matrix": cm.tolist(),
                           "per_class": row["per_class"]}
        print(f"p={p:g} Macro-F1={row['macro_f1']:.4f}, BalAcc="
              f"{row['balanced_accuracy']:.4f}, rank={int(retained.sum())}, "
              f"runtime={elapsed:.1f}s", flush=True)

    pd.DataFrame(rows).to_csv(OUT / "metrics.csv", index=False)
    (OUT / "details.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    run_manifest = {
        "experiment": "E6 circuit readout-noise pilot",
        "seed": 42,
        "config": "configs/academic_rare_class.yaml",
        "split_source": str(archive.relative_to(ROOT)),
        "source_seed_manifest": manifest,
        "split_sizes": {"train": len(ytr), "validation": len(yv), "test": len(yte)},
        "class_names": names,
        "supports": {split: {name: int(np.sum(y == i)) for i, name in enumerate(names)}
                     for split, y in (("train", ytr), ("validation", yv), ("test", yte))},
        "array_hashes": {key: sha256_array(z[key]) for key in
                         ("Xtr", "Ztr", "ytr", "Xv", "Zv", "yv", "Xte", "Zte", "yte", "landmarks")},
        "landmarks_sha256": manifest["landmarks_sha256"],
        "fixed_landmarks": True,
        "test_use": "final evaluation only; not used for feature fitting, landmark selection, or C selection",
        "validation_selection": "C in [0.1, 1, 5, 10], Macro-F1",
        "nystrom_psd_handling": "K_mm symmetrized; eigenvalues <= max(1e-10, 1e-8*lambda_max) discarded; retained positive spectrum whitened; no test data involved",
        "readout_error_levels": LEVELS,
        "noise_semantics": "PennyLane's supported measurement readout error model: independent symmetric bit flips with probability p per measured bit, applied analytically to the output distribution. No gate noise/finite shots; simulated channel is not hardware-calibrated noise.",
        "source_archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "shared_outcome_distribution_precompute_sec": shared_precompute_sec,
    }
    (OUT / "manifest.json").write_text(json.dumps(run_manifest, indent=2), encoding="utf-8")
    (OUT / "REPORT.md").write_text(
        "# E6 seed-42 circuit-noise pilot\n\n"
        "This pilot uses the archived rare-class 600/1000/5000 split and fixed 16 landmarks. "
        "Landmarks and data partitions are unchanged across channel levels. C is selected by validation Macro-F1 only. "
        "The test set is used once for final reporting.\n\n"
        "Noise uses the simulator's measurement-readout model: independent symmetric bit flips with probability p "
        "per measured bit, applied analytically to the full 16-outcome distribution immediately before recording "
        "the all-zero kernel outcome. This channel is supported by `NISQNoiseConfig`; no gate noise or finite-shot "
        "sampling is used. It is an idealized simulator channel, not calibrated hardware noise.\n\n"
        "`metrics.csv` contains final test metrics; `details.json` contains validation sweeps, per-class scores, "
        "kernel spectra, landmark matrices/transforms, and confusion matrices. The Nyström transform is recomputed "
        "from each condition's training-independent fixed landmark set, using only its K_mm; small/nonpositive "
        "eigenvalues are dropped under the documented threshold. The model's approximate Gram is PSD by feature construction.\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
