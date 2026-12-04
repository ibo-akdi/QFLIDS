"""Paired full-fidelity-kernel vs Nyström SVC diagnostic on one split."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import yaml
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.svm import SVC

from src.config import load_config
from src.data_pipeline import build_quantum_dataset, stratified_sample_indices
from src.quantum_kernel import compute_kernel_matrix, validate_kernel_matrix


def digest_arrays(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for value in arrays:
        arr = np.ascontiguousarray(value)
        h.update(arr.dtype.str.encode())
        h.update(str(arr.shape).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def paths() -> tuple[Path, Path, Path]:
    for root in (ROOT.parent / "CICIOT23", ROOT.parent.parent / "CICIOT23"):
        values = (root / "train" / "train.csv", root / "validation" / "validation.csv",
                  root / "test" / "test.csv")
        if all(p.is_file() for p in values):
            return values
    raise FileNotFoundError("CICIoT2023 train/validation/test CSVs not found")


def metrics(model: SVC, K: np.ndarray, y: np.ndarray, labels: np.ndarray,
            class_names: list[str]) -> dict:
    prediction = model.predict(K)
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "macro_f1": float(f1_score(y, prediction, labels=labels,
                                    average="macro", zero_division=0)),
        "class_report": classification_report(
            y, prediction, labels=labels, target_names=class_names,
            output_dict=True, zero_division=0,
        ),
        "confusion_matrix": confusion_matrix(y, prediction, labels=labels).tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/academic_rare_class.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-subset", type=int, default=90)
    parser.add_argument("--test-subset", type=int, default=90)
    parser.add_argument("--results-dir", required=True)
    args = parser.parse_args()
    out = Path(args.results_dir).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.config)
    cfg.data.train_csv, cfg.data.val_csv, cfg.data.test_csv = map(str, paths())
    cfg.data.random_seed = int(args.seed)
    data = build_quantum_dataset(
        cfg.data, seed=args.seed, results_dir=str(out / "dataset"),
        preprocessor_save_path=str(out / "preprocessor.pkl"),
    )
    # This paired exact-vs-Nyström diagnostic uses a small, class-covered subset
    # so the exact kernel remains computationally bounded. Preprocessing is
    # still fit by build_quantum_dataset on the full training split only.
    train_idx = stratified_sample_indices(
        data["y_train"], args.train_subset, seed=args.seed + 501,
        min_per_class=max(1, args.train_subset // len(data["class_names"])),
    )
    test_idx = stratified_sample_indices(
        data["y_test"], args.test_subset, seed=args.seed + 502,
        min_per_class=max(1, args.test_subset // len(data["class_names"])),
    )
    Xtr, ytr = data["X_train_enc"][train_idx], data["y_train"][train_idx]
    Xte, yte = data["X_test_enc"][test_idx], data["y_test"][test_idx]
    (out / "sample_indices.json").write_text(json.dumps({
        "train_indices_within_train_split": train_idx.tolist(),
        "test_indices_within_test_split": test_idx.tolist(),
        "train_support": {name: int(np.sum(ytr == i)) for i, name in enumerate(data["class_names"])},
        "test_support": {name: int(np.sum(yte == i)) for i, name in enumerate(data["class_names"])},
        "note": "Matched small class-covered diagnostic subset; not full-split utility evaluation.",
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    rank = 16
    if len(Xtr) < rank:
        raise ValueError("Training split is smaller than the declared Nyström rank")
    anchors = np.random.default_rng(args.seed).uniform(
        cfg.data.angle_range_min, cfg.data.angle_range_max,
        size=(rank, Xtr.shape[1]),
    )
    start = time.perf_counter()
    Ktr_full, sec_train_full = compute_kernel_matrix(Xtr, show_progress=False,
                                                      desc="full-train")
    Kte_full, sec_test_full = compute_kernel_matrix(Xte, Xtr, show_progress=False,
                                                    desc="full-test-train")
    full_seconds = time.perf_counter() - start
    full_validation = validate_kernel_matrix(Ktr_full, label="full train Gram")
    full_model = SVC(kernel="precomputed", C=cfg.svm.C,
                     class_weight="balanced", decision_function_shape="ovr",
                     random_state=args.seed)
    fit_start = time.perf_counter()
    full_model.fit(Ktr_full, ytr)
    full_fit_sec = time.perf_counter() - fit_start
    full_result = metrics(full_model, Kte_full, yte,
                          np.arange(len(data["class_names"])), data["class_names"])

    start = time.perf_counter()
    Kmm, sec_mm = compute_kernel_matrix(anchors, show_progress=False, desc="nystrom-mm")
    Ktm, sec_tm = compute_kernel_matrix(Xtr, anchors, show_progress=False,
                                        desc="nystrom-train-landmarks")
    Kvm, sec_vm = compute_kernel_matrix(Xte, anchors, show_progress=False,
                                        desc="nystrom-test-landmarks")
    eigenvalues, eigenvectors = np.linalg.eigh((Kmm + Kmm.T) / 2.0)
    keep = eigenvalues > max(float(eigenvalues.max()) * 1e-10, 1e-12)
    transform = eigenvectors[:, keep] / np.sqrt(eigenvalues[keep])[None, :]
    phi_train, phi_test = Ktm @ transform, Kvm @ transform
    Ktr_nys = phi_train @ phi_train.T
    Kte_nys = phi_test @ phi_train.T
    nystrom_seconds = time.perf_counter() - start
    nys_validation = validate_kernel_matrix(Ktr_nys, label="Nyström train Gram")
    approximation_error = float(np.linalg.norm(Ktr_full - Ktr_nys, "fro") /
                                max(np.linalg.norm(Ktr_full, "fro"), 1e-12))
    nys_model = SVC(kernel="precomputed", C=cfg.svm.C,
                    class_weight="balanced", decision_function_shape="ovr",
                    random_state=args.seed)
    fit_start = time.perf_counter()
    nys_model.fit(Ktr_nys, ytr)
    nys_fit_sec = time.perf_counter() - fit_start
    nys_result = metrics(nys_model, Kte_nys, yte,
                         np.arange(len(data["class_names"])), data["class_names"])

    common = {
        "seed": int(args.seed), "train_size": len(ytr), "test_size": len(yte),
        "train_digest": digest_arrays(Xtr, ytr), "test_digest": digest_arrays(Xte, yte),
        "class_names": data["class_names"], "C": float(cfg.svm.C),
        "class_weight": "balanced", "selection": "fixed C from config; no test tuning",
        "preprocessing_fit": "train split only", "landmark_source": "synthetic",
        "landmark_sha256": digest_arrays(anchors),
    }
    result = {
        "protocol": {**common, "full_train_split_rows": int(len(data["y_train"])),
                     "full_test_split_rows": int(len(data["y_test"])),
                     "subset_note": "Exact-vs-Nyström comparison is on matched 90-row class-covered train/test subsets; preprocessing fit remains full train-only."},
        "full_kernel_svc": {**full_result, "train_kernel_sec": sec_train_full,
                            "test_kernel_sec": sec_test_full,
                            "kernel_total_sec": full_seconds,
                            "fit_sec": full_fit_sec, "kernel_check": full_validation},
        "nystrom_svc": {**nys_result, "rank_requested": rank,
                        "rank_effective": int(np.sum(keep)),
                        "train_landmark_kernel_sec": sec_tm,
                        "test_landmark_kernel_sec": sec_vm,
                        "landmark_gram_sec": sec_mm,
                        "kernel_total_sec": nystrom_seconds,
                        "fit_sec": nys_fit_sec, "kernel_check": nys_validation,
                        "relative_frobenius_approximation_error": approximation_error},
        "comparison_note": "Both models use the same train/test rows, preprocessing, C, class weights, and precomputed-kernel SVC objective. Only the Gram representation differs. Synthetic landmarks are public protocol points, not train/test rows.",
        "completion_status": "success",
    }
    (out / "full_vs_nystrom.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    rows = []
    for name in ("full_kernel_svc", "nystrom_svc"):
        row = {key: value for key, value in result[name].items()
               if key in {"accuracy", "balanced_accuracy", "macro_f1", "fit_sec",
                          "kernel_total_sec"}}
        row.update({"seed": args.seed, "model": name,
                    "train_size": len(ytr), "test_size": len(yte)})
        rows.append(row)
    import pandas as pd
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    (out / "run_manifest.json").write_text(json.dumps({
        **common, "experiment": "paired full fidelity kernel vs Nyström SVC",
        "full_kernel_matrix_shape": list(Ktr_full.shape), "nystrom_rank": rank,
        "runtime_scope": "single-process simulator; no hardware/network claims",
        "completion_status": "success",
    }, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
