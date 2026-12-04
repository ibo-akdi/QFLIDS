"""Run matched supervisor sample-size and five-seed model checks.

Outputs are isolated beneath results/supervisor_revision. Test data is only
transformed and scored after each model's validation selection is locked.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_recall_fscore_support)
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "results/supervisor_revision/sample_size_study/runs_attempt02"
DATA = ROOT / "results/supervisor_revision/sample_size_study/data_attempt02"
SEEDS = (42, 123, 2026, 31415, 27182)
SIZES = (600, 1200, 2400, 4800)
RUNS = tuple((s, n) for s in SEEDS[:3] for n in SIZES) + ((31415, 600), (27182, 600))
CLASSES = ("Benign", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web", "BruteForce", "Malware")
LABELS = np.arange(9)
C_GRID = (0.1, 1.0, 5.0, 10.0)
GAMMA_GRID = ("scale", 0.25, 1.0)


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    p, r, f, support = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1_fixed_9": float(f1_score(y_true, y_pred, labels=LABELS,
                                             average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=LABELS,
                                       average="weighted", zero_division=0)),
        "per_class": {name: {"precision": float(p[i]), "recall": float(r[i]),
                              "f1": float(f[i]), "support": int(support[i])}
                       for i, name in enumerate(CLASSES)},
        "confusion_matrix": cm.tolist(),
    }


def choose_rbf(Xtr, ytr, Xv, yv, seed):
    rows = []
    for c in C_GRID:
        for gamma in GAMMA_GRID:
            model = SVC(kernel="rbf", C=c, gamma=gamma, class_weight="balanced",
                        decision_function_shape="ovr", random_state=seed)
            model.fit(Xtr, ytr)
            mv = metrics(yv, model.predict(Xv))
            rows.append({"C": c, "gamma": gamma,
                         "validation_macro_f1_fixed_9": mv["macro_f1_fixed_9"],
                         "validation_balanced_accuracy": mv["balanced_accuracy"]})
    selected = max(rows, key=lambda x: (x["validation_macro_f1_fixed_9"], -x["C"]))
    return selected, rows


def choose_precomputed(Ktr, ytr, Kv, yv, seed):
    rows = []
    for c in C_GRID:
        model = SVC(kernel="precomputed", C=c, class_weight="balanced",
                    decision_function_shape="ovr", random_state=seed)
        model.fit(Ktr, ytr)
        mv = metrics(yv, model.predict(Kv))
        rows.append({"C": c, "validation_macro_f1_fixed_9": mv["macro_f1_fixed_9"],
                     "validation_balanced_accuracy": mv["balanced_accuracy"]})
    selected = max(rows, key=lambda x: (x["validation_macro_f1_fixed_9"], -x["C"]))
    return selected, rows


def run() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite model-study output: {OUT}")
    if not (DATA / "data_manifest.json").is_file():
        raise FileNotFoundError("Validated nested clean data manifest is required")
    OUT.mkdir(parents=True, exist_ok=False)
    data_manifest_path = DATA / "data_manifest.json"
    data_manifest_sha = file_sha(data_manifest_path)

    from src.config import CATEGORIES
    from src.data_pipeline import GlobalPreprocessor, encode_labels
    from src.quantum_kernel import compute_kernel_matrix
    from src.clean_e6_runner import nystrom_transform_from_kmm, synthetic_landmarks

    if tuple(CATEGORIES) != CLASSES:
        raise RuntimeError("Fixed nine-class order differs from project configuration")

    summary = {"status": "RUNNING", "seeds": list(SEEDS), "sample_size_seeds": list(SEEDS[:3]),
               "five_seed_baseline_size": 600, "train_sizes": list(SIZES),
               "class_order": list(CLASSES), "results": [], "models_trained": True,
               "test_selection_policy": "test processed only after validation model selection and final fit",
               "preprocessing_policy": "GlobalPreprocessor fit on current training subset only",
               "data_manifest_sha256": data_manifest_sha,
               "source_data_manifest": str(data_manifest_path.relative_to(ROOT)),
               "runner_sha256": file_sha(Path(__file__)),
               "python_version": __import__("sys").version,
               "numpy_version": np.__version__}
    manifest = {"status": "RUNNING", "output": str(OUT.relative_to(ROOT)),
                "data_manifest_sha256": data_manifest_sha,
                "runner_sha256": summary["runner_sha256"],
                "planned_runs": [{"seed": s, "train_size": n} for s,n in RUNS],
                "completed_runs": [], "models_trained": True}
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for seed, size in RUNS:
            stem = f"seed{seed}_train{size}"
            npz_path = DATA / f"{stem}.npz"
            data_hash = file_sha(npz_path)
            with np.load(npz_path, allow_pickle=False) as z:
                Xtr_raw = np.asarray(z["X_train"], dtype=np.float64)
                Xv_raw = np.asarray(z["X_validation"], dtype=np.float64)
                Xt_raw = np.asarray(z["X_test"], dtype=np.float64)
                ytr_raw, yv_raw, yt_raw = (z["raw_labels_train"], z["raw_labels_validation"],
                                            z["raw_labels_test"])
            ytr, _, names = encode_labels(ytr_raw, task="multiclass")
            yv, _, _ = encode_labels(yv_raw, task="multiclass")
            yt, _, _ = encode_labels(yt_raw, task="multiclass")
            if tuple(names) != CLASSES:
                raise RuntimeError(f"Class order mismatch for {seed}/{size}: {names}")
            prep = GlobalPreprocessor(n_components=4, angle_min=0.0,
                                      angle_max=3.14159265358979, random_state=42)
            prep.fit(Xtr_raw)
            Xtr = prep.transform(Xtr_raw)
            Xv = prep.transform(Xv_raw)
            preprocessor_path = OUT / f"{stem}_preprocessor.pkl"
            with preprocessor_path.open("wb") as stream:
                pickle.dump(prep, stream, protocol=pickle.HIGHEST_PROTOCOL)
            row = {"seed": seed, "train_size": size, "data_sha256": data_hash,
                   "preprocessor_sha256": file_sha(preprocessor_path),
                   "train_support": dict(zip(CLASSES, np.bincount(ytr, minlength=9).tolist())),
                   "validation_support": dict(zip(CLASSES, np.bincount(yv, minlength=9).tolist())),
                   "test_support": dict(zip(CLASSES, np.bincount(yt, minlength=9).tolist())),
                   "models": {}}

            # Matched 4-feature classical RBF-SVM; all selection uses validation.
            started = time.perf_counter()
            selected, candidates = choose_rbf(Xtr, ytr, Xv, yv, seed)
            model = SVC(kernel="rbf", C=selected["C"], gamma=selected["gamma"],
                        class_weight="balanced", decision_function_shape="ovr", random_state=seed)
            model.fit(Xtr, ytr)
            Xt = prep.transform(Xt_raw)
            pred = model.predict(Xt)
            row["models"]["classical_rbf_svm_pca4"] = {
                "feature_count": 4, "selected_params": selected,
                "validation_candidates": candidates, "test_metrics": metrics(yt, pred),
                "runtime_seconds": time.perf_counter() - started,
            }

            # Quantum Nyström SVC, same 4-D encoded inputs; fixed 16 synthetic landmarks.
            started = time.perf_counter()
            landmarks = synthetic_landmarks(seed)
            Kmm, t_kmm = compute_kernel_matrix(landmarks, n_qubits=4,
                                               show_progress=False, desc="Supervisor Kmm")
            transform, diag = nystrom_transform_from_kmm(Kmm)
            Ktr_lm, t_train = compute_kernel_matrix(Xtr, landmarks, n_qubits=4,
                                                    show_progress=False, desc="Supervisor train map")
            Kv_lm, t_val = compute_kernel_matrix(Xv, landmarks, n_qubits=4,
                                                 show_progress=False, desc="Supervisor validation map")
            Phi_tr, Phi_v = Ktr_lm @ transform, Kv_lm @ transform
            Ktr_nys, Kv_nys = Phi_tr @ Phi_tr.T, Phi_v @ Phi_tr.T
            selected, candidates = choose_precomputed(Ktr_nys, ytr, Kv_nys, yv, seed)
            model = SVC(kernel="precomputed", C=selected["C"], class_weight="balanced",
                        decision_function_shape="ovr", random_state=seed)
            model.fit(Ktr_nys, ytr)
            Kt_lm, t_test = compute_kernel_matrix(Xt, landmarks, n_qubits=4,
                                                  show_progress=False, desc="Supervisor test map")
            Phi_t = Kt_lm @ transform
            pred = model.predict(Phi_t @ Phi_tr.T)
            row["models"]["quantum_nystrom_svc_pca4"] = {
                "feature_count": 4, "landmark_count": 16,
                "landmark_sha256": hashlib.sha256(np.ascontiguousarray(landmarks).tobytes()).hexdigest(),
                "kmm_diagnostics": {k: v for k, v in diag.items() if k != "eigenvalues"},
                "selected_params": selected, "validation_candidates": candidates,
                "test_metrics": metrics(yt, pred),
                "runtime_seconds": time.perf_counter() - started,
                "kernel_seconds": {"kmm": t_kmm, "train_map": t_train,
                                   "validation_map": t_val, "test_map": t_test},
            }

            # Exact full-kernel QKSVM is restricted to 600/1200 to control cubic SVC cost.
            if size <= 1200:
                started = time.perf_counter()
                Ktr, t_train = compute_kernel_matrix(Xtr, n_qubits=4,
                                                     show_progress=False, desc="Supervisor exact train")
                Kv, t_val = compute_kernel_matrix(Xv, Xtr, n_qubits=4,
                                                  show_progress=False, desc="Supervisor exact validation")
                selected, candidates = choose_precomputed(Ktr, ytr, Kv, yv, seed)
                model = SVC(kernel="precomputed", C=selected["C"], class_weight="balanced",
                            decision_function_shape="ovr", random_state=seed)
                model.fit(Ktr, ytr)
                Kt, t_test = compute_kernel_matrix(Xt, Xtr, n_qubits=4,
                                                   show_progress=False, desc="Supervisor exact test")
                pred = model.predict(Kt)
                row["models"]["quantum_exact_svc_pca4"] = {
                    "feature_count": 4, "selected_params": selected,
                    "validation_candidates": candidates, "test_metrics": metrics(yt, pred),
                    "runtime_seconds": time.perf_counter() - started,
                    "kernel_seconds": {"train": t_train, "validation": t_val, "test": t_test},
                }
            else:
                row["models"]["quantum_exact_svc_pca4"] = {
                    "status": "NOT_RUN", "reason": "Predeclared computational boundary: exact precomputed-kernel SVC limited to n<=1200; Nyström evaluated at 2400/4800"
                }

            # LightGBM controls, fixed configuration; separate raw-46 budget and PCA4 budget.
            try:
                from lightgbm import LGBMClassifier
                for key, A, B, T, feature_count in (
                    ("lightgbm_pca4", Xtr, Xv, Xt, 4),
                    ("lightgbm_raw46", Xtr_raw, Xv_raw, Xt_raw, 46),
                ):
                    started = time.perf_counter()
                    lgb = LGBMClassifier(n_estimators=180, learning_rate=0.05,
                                         num_leaves=15, max_depth=-1,
                                         class_weight="balanced", random_state=seed,
                                         verbosity=-1, n_jobs=1)
                    lgb.fit(A, ytr)
                    pred = lgb.predict(T)
                    row["models"][key] = {"feature_count": feature_count,
                                           "fixed_config": {"n_estimators":180,"learning_rate":0.05,
                                                            "num_leaves":15,"class_weight":"balanced"},
                                           "test_metrics": metrics(yt, pred),
                                           "runtime_seconds": time.perf_counter()-started}
            except ImportError:
                row["models"]["lightgbm_pca4"] = {"status": "NOT_AVAILABLE"}
                row["models"]["lightgbm_raw46"] = {"status": "NOT_AVAILABLE"}

            summary["results"].append(row)
            manifest["completed_runs"].append({"seed": seed, "train_size": size,
                                                 "data_sha256": data_hash,
                                                 "preprocessor_sha256": row["preprocessor_sha256"]})
            (OUT / "results_partial.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            print(f"COMPLETED seed={seed} n={size} models={','.join(row['models'])}", flush=True)
    summary["status"] = "COMPLETED"
    manifest["status"] = "COMPLETED"
    (OUT / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest["results_sha256"] = file_sha(OUT / "results.json")
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("ALL_SUPERVISOR_MODEL_STUDIES_COMPLETED")


if __name__ == "__main__":
    run()
