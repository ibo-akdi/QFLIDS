"""Run one isolated extended-validation central-model cell with saved estimators."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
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
from SUPERVISOR_EXTENDED_VALIDATION.resource_guard import emit_stage
OUT: Path
DATA: Path
SEEDS = (7, 11, 17, 23, 29, 31, 37, 42, 43, 47, 53, 59, 61, 67, 71, 73, 123, 2026, 27182, 31415)
SIZES = (600, 1200, 2400, 4800, 10000, 25000, 50000)
RUNS: tuple[tuple[int,int], ...]
CLASSES = ("Benign", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web", "BruteForce", "Malware")
LABELS = np.arange(9)
C_GRID = (0.1, 1.0, 5.0, 10.0)
GAMMA_GRID = ("scale", 0.25, 1.0)


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def state_fingerprint(model) -> str:
    """Hash learned estimator state separately from the serialized file hash."""
    digest = hashlib.sha256()
    for name in ("classes_", "support_", "support_vectors_", "_dual_coef_", "_intercept_",
                 "_n_support", "_probA", "_probB", "n_iter_", "fit_status_"):
        if hasattr(model, name):
            raw = getattr(model, name)
            digest.update(name.encode("utf-8"))
            if raw is None:
                digest.update(b"<none>")
                continue
            value = np.asarray(raw)
            digest.update(str(value.shape).encode("ascii")); digest.update(value.dtype.str.encode("ascii"))
            if value.dtype.hasobject:
                digest.update(repr(value.tolist()).encode("utf-8"))
            else:
                digest.update(np.ascontiguousarray(value).tobytes())
    if hasattr(model, "booster_"):
        digest.update(model.booster_.model_to_string().encode("utf-8"))
    digest.update(json.dumps(model.get_params(deep=True), sort_keys=True, default=str).encode("utf-8"))
    return digest.hexdigest()


def persist_estimator(model, path: Path, provenance: dict) -> dict:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite immutable estimator checkpoint: {path}")
    payload = pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    if tmp.exists():
        raise FileExistsError(f"Temporary estimator file already exists: {tmp}")
    try:
        with tmp.open("xb") as stream:
            stream.write(payload); stream.flush(); os.fsync(stream.fileno())
        if path.exists():
            raise FileExistsError(f"Estimator target appeared during save: {path}")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return {"path": path.relative_to(OUT).as_posix(),
            "checkpoint_file_sha256": file_sha(path),
            "model_state_sha256": state_fingerprint(model),
            "checkpoint_bytes": int(path.stat().st_size), **provenance}


def record_model(key: str, model, path: Path, row: dict, seed: int, size: int,
                 selected_params: dict, validation_metrics: dict, test_metrics: dict) -> dict:
    provenance = {"model": key, "seed": seed, "train_size": size,
                  "data_sha256": row["data_sha256"],
                  "preprocessor_sha256": row["preprocessor_sha256"],
                  "selected_params": selected_params,
                  "validation_metrics": validation_metrics,
                  "test_metrics_sha256": hashlib.sha256(json.dumps(test_metrics, sort_keys=True).encode()).hexdigest(),
                  "test_used_for_selection": False}
    saved = persist_estimator(model, path, provenance)
    with path.open("rb") as stream:
        loaded = pickle.load(stream)
    if state_fingerprint(loaded) != saved["model_state_sha256"]:
        raise RuntimeError(f"Persisted model state changed on reload: {path.name}")
    if file_sha(path) != saved["checkpoint_file_sha256"]:
        raise RuntimeError(f"Estimator checkpoint checksum changed on reload: {path.name}")
    return saved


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
    emit_stage("classical_rbf_validation_grid", "start", candidate_count=len(C_GRID) * len(GAMMA_GRID))
    for c in C_GRID:
        for gamma in GAMMA_GRID:
            emit_stage("classical_rbf_candidate", "start", C=c, gamma=gamma)
            model = SVC(kernel="rbf", C=c, gamma=gamma, class_weight="balanced",
                        decision_function_shape="ovr", random_state=seed)
            model.fit(Xtr, ytr)
            mv = metrics(yv, model.predict(Xv))
            rows.append({"C": c, "gamma": gamma,
                         "validation_macro_f1_fixed_9": mv["macro_f1_fixed_9"],
                         "validation_balanced_accuracy": mv["balanced_accuracy"]})
            emit_stage("classical_rbf_candidate", "complete", C=c, gamma=gamma,
                       validation_macro_f1_fixed_9=mv["macro_f1_fixed_9"])
    selected = max(rows, key=lambda x: (x["validation_macro_f1_fixed_9"], -x["C"]))
    emit_stage("classical_rbf_validation_grid", "complete", selected_C=selected["C"],
               selected_gamma=selected["gamma"])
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

    summary = {"status": "RUNNING", "seeds": sorted({s for s,_ in RUNS}), "train_sizes": sorted({n for _,n in RUNS}),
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
            emit_stage("data_load", "start", seed=seed, train_size=size)
            with np.load(npz_path, allow_pickle=False) as z:
                Xtr_raw = np.asarray(z["X_train"], dtype=np.float64)
                Xv_raw = np.asarray(z["X_validation"], dtype=np.float64)
                Xt_raw = np.asarray(z["X_test"], dtype=np.float64)
                ytr_raw, yv_raw, yt_raw = (z["raw_labels_train"], z["raw_labels_validation"],
                                            z["raw_labels_test"])
            emit_stage("data_load", "complete", train_rows=len(Xtr_raw), validation_rows=len(Xv_raw),
                       test_rows=len(Xt_raw), raw_features=int(Xtr_raw.shape[1]))
            emit_stage("label_encoding", "start")
            ytr, _, names = encode_labels(ytr_raw, task="multiclass")
            yv, _, _ = encode_labels(yv_raw, task="multiclass")
            yt, _, _ = encode_labels(yt_raw, task="multiclass")
            emit_stage("label_encoding", "complete", class_count=len(names))
            if tuple(names) != CLASSES:
                raise RuntimeError(f"Class order mismatch for {seed}/{size}: {names}")
            prep = GlobalPreprocessor(n_components=4, angle_min=0.0,
                                      angle_max=3.14159265358979, random_state=42)
            emit_stage("train_only_preprocessing_fit", "start")
            prep.fit(Xtr_raw)
            emit_stage("train_only_preprocessing_fit", "complete")
            emit_stage("preprocessing_train_validation_transform", "start")
            Xtr = prep.transform(Xtr_raw)
            Xv = prep.transform(Xv_raw)
            emit_stage("preprocessing_train_validation_transform", "complete", model_features=int(Xtr.shape[1]))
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
            emit_stage("classical_rbf_final_fit", "start", selected_C=selected["C"],
                       selected_gamma=selected["gamma"])
            model = SVC(kernel="rbf", C=selected["C"], gamma=selected["gamma"],
                        class_weight="balanced", decision_function_shape="ovr", random_state=seed)
            model.fit(Xtr, ytr)
            emit_stage("classical_rbf_final_fit", "complete")
            emit_stage("test_preprocessing_and_inference_classical_rbf", "start")
            Xt = prep.transform(Xt_raw)
            pred = model.predict(Xt)
            classical_val = metrics(yv, model.predict(Xv))
            classical_test = metrics(yt, pred)
            emit_stage("test_preprocessing_and_inference_classical_rbf", "complete")
            emit_stage("classical_rbf_checkpoint_persistence", "start")
            cp = record_model("classical_rbf_svm_pca4", model, OUT / f"{stem}_classical_rbf_svm_pca4.pkl",
                              row, seed, size, selected, classical_val, classical_test)
            emit_stage("classical_rbf_checkpoint_persistence", "complete",
                       checkpoint_bytes=cp["checkpoint_bytes"])
            row["models"]["classical_rbf_svm_pca4"] = {
                "feature_count": 4, "selected_params": selected,
                "validation_candidates": candidates, "validation_metrics": classical_val,
                "test_metrics": classical_test, "checkpoint": cp,
                "runtime_seconds": time.perf_counter() - started,
            }

            # Quantum Nyström SVC, same 4-D encoded inputs; fixed 16 synthetic landmarks.
            started = time.perf_counter()
            emit_stage("nystrom_landmark_generation", "start", landmark_count=16)
            landmarks = synthetic_landmarks(seed)
            emit_stage("nystrom_landmark_generation", "complete")
            emit_stage("quantum_kernel_kmm", "start", shape=[16, 16])
            Kmm, t_kmm = compute_kernel_matrix(landmarks, n_qubits=4,
                                               show_progress=False, desc="Supervisor Kmm")
            emit_stage("quantum_kernel_kmm", "complete", seconds=t_kmm)
            transform, diag = nystrom_transform_from_kmm(Kmm)
            emit_stage("quantum_train_landmark_map", "start", rows=len(Xtr), landmarks=len(landmarks))
            Ktr_lm, t_train = compute_kernel_matrix(Xtr, landmarks, n_qubits=4,
                                                    show_progress=False, desc="Supervisor train map")
            emit_stage("quantum_train_landmark_map", "complete", seconds=t_train)
            emit_stage("quantum_validation_landmark_map", "start", rows=len(Xv))
            Kv_lm, t_val = compute_kernel_matrix(Xv, landmarks, n_qubits=4,
                                                 show_progress=False, desc="Supervisor validation map")
            emit_stage("quantum_validation_landmark_map", "complete", seconds=t_val)
            emit_stage("nystrom_feature_and_dense_gram_construction", "start", train_rows=len(Xtr), rank=16)
            Phi_tr, Phi_v = Ktr_lm @ transform, Kv_lm @ transform
            Ktr_nys, Kv_nys = Phi_tr @ Phi_tr.T, Phi_v @ Phi_tr.T
            emit_stage("nystrom_feature_and_dense_gram_construction", "complete",
                       train_gram_bytes=int(Ktr_nys.nbytes), validation_gram_bytes=int(Kv_nys.nbytes))
            emit_stage("quantum_nystrom_svc_validation_grid", "start", candidate_count=len(C_GRID))
            selected, candidates = choose_precomputed(Ktr_nys, ytr, Kv_nys, yv, seed)
            emit_stage("quantum_nystrom_svc_validation_grid", "complete", selected_C=selected["C"])
            emit_stage("quantum_nystrom_svc_final_fit", "start")
            model = SVC(kernel="precomputed", C=selected["C"], class_weight="balanced",
                        decision_function_shape="ovr", random_state=seed)
            model.fit(Ktr_nys, ytr)
            emit_stage("quantum_nystrom_svc_final_fit", "complete")
            quantum_val = metrics(yv, model.predict(Kv_nys))
            emit_stage("quantum_test_landmark_map", "start", rows=len(Xt))
            Kt_lm, t_test = compute_kernel_matrix(Xt, landmarks, n_qubits=4,
                                                  show_progress=False, desc="Supervisor test map")
            emit_stage("quantum_test_landmark_map", "complete", seconds=t_test)
            Phi_t = Kt_lm @ transform
            pred = model.predict(Phi_t @ Phi_tr.T)
            quantum_test = metrics(yt, pred)
            emit_stage("quantum_nystrom_svc_checkpoint_persistence", "start")
            cp = record_model("quantum_nystrom_svc_pca4", model,
                              OUT / f"{stem}_quantum_nystrom_svc_pca4.pkl", row, seed, size,
                              selected, quantum_val, quantum_test)
            emit_stage("quantum_nystrom_svc_checkpoint_persistence", "complete",
                       checkpoint_bytes=cp["checkpoint_bytes"])
            row["models"]["quantum_nystrom_svc_pca4"] = {
                "feature_count": 4, "landmark_count": 16,
                "landmark_sha256": hashlib.sha256(np.ascontiguousarray(landmarks).tobytes()).hexdigest(),
                "kmm_diagnostics": {k: v for k, v in diag.items() if k != "eigenvalues"},
                "selected_params": selected, "validation_candidates": candidates,
                "validation_metrics": quantum_val, "test_metrics": quantum_test,
                "checkpoint": cp,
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
                exact_val = metrics(yv, model.predict(Kv))
                Kt, t_test = compute_kernel_matrix(Xt, Xtr, n_qubits=4,
                                                   show_progress=False, desc="Supervisor exact test")
                pred = model.predict(Kt)
                exact_test = metrics(yt, pred)
                cp = record_model("quantum_exact_svc_pca4", model,
                                  OUT / f"{stem}_quantum_exact_svc_pca4.pkl", row, seed, size, selected,
                                  exact_val, exact_test)
                row["models"]["quantum_exact_svc_pca4"] = {
                    "feature_count": 4, "selected_params": selected,
                    "validation_candidates": candidates, "validation_metrics": exact_val,
                    "test_metrics": exact_test, "checkpoint": cp,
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
                    emit_stage(key + "_fit", "start", rows=len(A), features=feature_count)
                    lgb.fit(A, ytr)
                    emit_stage(key + "_fit", "complete")
                    val_metrics = metrics(yv, lgb.predict(B))
                    pred = lgb.predict(T)
                    test_metrics = metrics(yt, pred)
                    cp = record_model(key, lgb, OUT / f"{stem}_{key}.pkl", row, seed, size,
                                      {"fixed_config": {"n_estimators":180,"learning_rate":0.05,
                                                         "num_leaves":15,"class_weight":"balanced"}},
                                      val_metrics, test_metrics)
                    row["models"][key] = {"feature_count": feature_count,
                                           "fixed_config": {"n_estimators":180,"learning_rate":0.05,
                                                            "num_leaves":15,"class_weight":"balanced"},
                                           "validation_metrics": val_metrics, "test_metrics": test_metrics,
                                           "checkpoint": cp,
                                           "runtime_seconds": time.perf_counter()-started}
            except ImportError:
                row["models"]["lightgbm_pca4"] = {"status": "NOT_AVAILABLE"}
                row["models"]["lightgbm_raw46"] = {"status": "NOT_AVAILABLE"}

            emit_stage("cell_result_persistence", "start")
            summary["results"].append(row)
            manifest["completed_runs"].append({"seed": seed, "train_size": size,
                                                 "data_sha256": data_hash,
                                                 "preprocessor_sha256": row["preprocessor_sha256"]})
            (OUT / "results_partial.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            emit_stage("cell_result_persistence", "complete")
            print(f"COMPLETED seed={seed} n={size} models={','.join(row['models'])}", flush=True)
    summary["status"] = "COMPLETED"
    manifest["status"] = "COMPLETED"
    (OUT / "results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest["results_sha256"] = file_sha(OUT / "results.json")
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("ALL_SUPERVISOR_MODEL_STUDIES_COMPLETED")


def main(argv: list[str] | None = None) -> int:
    global OUT, DATA, RUNS
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("small", "large"), required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    parser.add_argument("--size", type=int, choices=SIZES, required=True)
    args = parser.parse_args(argv)
    if args.phase == "small":
        if args.size > 4800: parser.error("small phase is limited to sizes <= 4800")
        DATA = ROOT / "results/supervisor_extended_validation/data_attempt02"
        OUT = ROOT / "results/supervisor_extended_validation/central_small_attempt02" / f"seed{args.seed}_n{args.size}"
    else:
        if args.seed not in (42,123,2026,31415,27182) or args.size < 10000:
            parser.error("large phase is limited to the predeclared five seeds and sizes >= 10000")
        DATA = ROOT / "results/supervisor_extended_validation/large_sample_data_attempt01"
        OUT = ROOT / "results/supervisor_extended_validation/central_large_attempt02" / f"seed{args.seed}_n{args.size}"
    data_manifest = json.loads((DATA / "data_manifest.json").read_text(encoding="utf-8"))
    item_manifest_path = DATA / f"seed{args.seed}_train{args.size}.manifest.json"
    item_manifest = json.loads(item_manifest_path.read_text(encoding="utf-8"))
    data_path = DATA / f"seed{args.seed}_train{args.size}.npz"
    data_hash = file_sha(data_path)
    indexed = data_manifest.get("samples", {}).get(str(args.seed), {}).get(str(args.size), {})
    if item_manifest.get("artifact_sha256") != data_hash or indexed.get("artifact_sha256") != data_hash:
        raise RuntimeError("Preflight NPZ fingerprint does not match both clean manifests")
    with np.load(data_path, allow_pickle=False) as archive:
        expected = {"train": args.size, "validation": 1000, "test": 5000}
        identity = {}
        for split, count in expected.items():
            X = archive[f"X_{split}"]
            ids = archive[f"feature_ids_{split}"].astype(str).tolist()
            if X.shape != (count, 46) or len(ids) != count or len(set(ids)) != count or not np.isfinite(X).all():
                raise RuntimeError(f"Clean artifact integrity failed for {split}")
            identity[split] = set(ids)
        if any(identity[a] & identity[b] for a,b in (("train","validation"),("train","test"),("validation","test"))):
            raise RuntimeError("Clean train/validation/test feature identities overlap")
    RUNS = ((args.seed,args.size),)
    run()
    manifest_path = OUT / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    result_doc = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    models_in_result = result_doc["results"][0]["models"]
    checkpoint_records = {}
    for model_name, model_doc in models_in_result.items():
        checkpoint = model_doc.get("checkpoint")
        if checkpoint:
            full = OUT / checkpoint["path"]
            if not full.is_file() or file_sha(full) != checkpoint["checkpoint_file_sha256"]:
                raise RuntimeError(f"Checkpoint file verification failed for {model_name}")
            checkpoint_records[model_name] = checkpoint
    manifest.update({"extended_phase": args.phase, "seed": args.seed, "train_size": args.size,
                     "data_npz_sha256": data_hash, "data_manifest_sha256": file_sha(DATA / "data_manifest.json"),
                     "data_item_manifest_sha256": file_sha(item_manifest_path),
                     "extended_config_sha256": file_sha(ROOT / "SUPERVISOR_EXTENDED_VALIDATION/experiment_config.json"),
                     "checkpoint_records": checkpoint_records,
                     "test_used_for_model_selection": False,
                     "split_feature_identity_overlap": {"train-validation":0,"train-test":0,"validation-test":0}})
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
