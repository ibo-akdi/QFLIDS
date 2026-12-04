"""Audit E8 split content and the E7-H0/E8 three-client 600-row reference."""
from __future__ import annotations

import ast
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import load_config
from src.data_pipeline import GlobalPreprocessor, load_ciciot2023_split
from src.federation import FedQKSVMServer
from src.quantum_kernel import compute_kernel_matrix
from src.scalability import audit_split_content, nested_stratified_indices, validate_shared_reference

OUT = ROOT / "results" / "e8_integrity_reference_audit_20261021_v2"
E8_ROOT = ROOT / "results" / "e8_scalability_pilot_seed42_20261021"
E7_ROOT = ROOT / "results" / "e7_budget_matched_multiseed_42_123_2026_20261021"
E4_ROOT = ROOT / "results" / "e4_aggregation_multiseed_seed42_123_2026_20261020"
E1_SPLITS = ROOT / "results" / "academic_e1_rare_class_seed42_20261019" / "data" / "sampled_splits.npz"


def metric_values(cm: np.ndarray) -> dict:
    cm = np.asarray(cm, dtype=float)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    tp = np.diag(cm)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)
    total = cm.sum()
    return {"accuracy": float(tp.sum() / total) if total else 0.0,
            "balanced_accuracy": float(recall.mean()), "macro_f1": float(f1.mean())}


def per_row_hashes(X: np.ndarray, y: np.ndarray) -> list[str]:
    from src.scalability import row_content_hashes
    return row_content_hashes(X, y)[1]


def checkpoint_state(path: Path):
    with path.open("rb") as f:
        return pickle.load(f)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config(str(ROOT / "configs" / "academic_rare_class.yaml"))
    cfg.data.train_csv = str(ROOT.parent / "CICIOT23" / "train" / "train.csv")
    candidate_cache = OUT / "replayed_train_candidate.npz"
    if candidate_cache.exists():
        cached = np.load(candidate_cache, allow_pickle=False)
        Xcandidate, yc, names = cached["X"], cached["y"], cached["names"].tolist()
        train_source = json.loads((OUT / "replayed_train_source_report.json").read_text(encoding="utf-8"))
    else:
        Xcandidate, yc, _, names, train_source = load_ciciot2023_split(
            cfg.data.train_csv, n_total=2400, min_samples_per_raw_label=10,
            task="multiclass", seed=42, label="E8 audit exact candidate replay", return_report=True,
        )
        np.savez_compressed(candidate_cache, X=Xcandidate, y=yc, names=np.asarray(names))
        (OUT / "replayed_train_source_report.json").write_text(json.dumps(train_source, indent=2), encoding="utf-8")
    candidate_ix = nested_stratified_indices(yc, [600, 1200, 2400], seed=42)
    with np.load(E1_SPLITS, allow_pickle=True) as e1:
        Xv_e8, yv_e8 = e1["Xv"].astype(float), e1["yv"].astype(int)
        Xte_e8, yte_e8 = e1["Xte"].astype(float), e1["yte"].astype(int)
        names = e1["names"].tolist()
    Xtr_e8 = Xcandidate[candidate_ix[600]]
    ytr_e8 = yc[candidate_ix[600]]

    e7_by_seed = {}
    split_audit_by_seed = {}
    for seed in [42, 123, 2026]:
        archive = E4_ROOT / f"seed_{seed}" / "fixed_splits_and_map.npz"
        if not archive.exists():
            raise FileNotFoundError(archive)
        with np.load(archive, allow_pickle=False) as z:
            d = {key: z[key].copy() for key in z.files}
        e7_by_seed[seed] = d
        split_audit_by_seed[str(seed)] = audit_split_content({
            "train": (d["Xtr"], d["ytr"]),
            "validation": (d["Xv"], d["yv"]),
            "test": (d["Xte"], d["yte"]),
        })

    e8_split_audit = audit_split_content({
        "train": (Xtr_e8, ytr_e8),
        "validation": (Xv_e8, yv_e8),
        "test": (Xte_e8, yte_e8),
    })
    e7_42 = e7_by_seed[42]
    same = validate_shared_reference(e7_42, {
        "Xtr": e7_42["Xtr"], "ytr": e7_42["ytr"],
        "Xv": e7_42["Xv"], "yv": e7_42["yv"],
        "Xte": e7_42["Xte"], "yte": e7_42["yte"],
    })
    (OUT / "reference_arrays.json").write_text(json.dumps({"E7_archive_self_check": same}, indent=2))

    # Compare the archived E7 H0 protocol to the already-run E8 three-client row.
    e7_manifest_path = E7_ROOT / "seed_42" / "H0_homogeneous_3" / "experiment_manifest.json"
    e8_manifest_path = E8_ROOT / "E8A_clients_3" / "experiment_manifest.json"
    e7_manifest = json.loads(e7_manifest_path.read_text(encoding="utf-8"))
    e8_manifest = json.loads(e8_manifest_path.read_text(encoding="utf-8"))
    e7_seed_manifest = json.loads((E7_ROOT / "seed_42" / "seed_manifest.json").read_text(encoding="utf-8"))
    e7_part = json.loads((E7_ROOT / "seed_42" / "client_partition.json").read_text(encoding="utf-8"))
    e8_part = json.loads((E8_ROOT / "E8A_clients_3" / "client_partition.json").read_text(encoding="utf-8"))["indices_by_client"]
    e7_cmp = E7_ROOT / "seed_42" / "H0_homogeneous_3"
    e8_cmp = E8_ROOT / "E8A_clients_3"
    e7_metrics = json.loads((e7_cmp / "test_metrics.json").read_text(encoding="utf-8"))
    e8_metrics = json.loads((e8_cmp / "test_metrics.json").read_text(encoding="utf-8"))
    e7_rounds = __import__("pandas").read_csv(e7_cmp / "round_metrics.csv")
    e8_rounds = __import__("pandas").read_csv(e8_cmp / "round_metrics.csv")
    e8_round1 = checkpoint_state(e8_cmp / "checkpoint_round_01.pkl")["round_metrics"][0]
    e8_initial_hash = e8_round1.get("hash_before", e8_round1.get("state_hash_before"))
    e7_effective = dict(e7_manifest["config"])
    e8_effective = dict(e8_manifest["config"])
    for effective in (e7_effective, e8_effective):
        if effective.get("local_epochs_by_client") is None:
            effective["local_epochs_by_client"] = [effective["local_epochs"]] * effective["n_clients"]

    prep = GlobalPreprocessor(n_components=4, random_state=42)
    Ztr_e8 = prep.fit_transform(Xtr_e8)
    Zv_e8, Zte_e8 = prep.transform(Xv_e8), prep.transform(Xte_e8)
    # The seeded shared map can be compared directly to the archived E7 map.
    server = FedQKSVMServer(n_clients=3, max_sv=16, seed=42)
    init = server.initialize(None, None, n_classes=9, landmark_source="synthetic")
    e8_state = checkpoint_state(e8_cmp / "checkpoint_round_01.pkl")["global_state"]
    e8_transform = e8_state.nystrom_transform
    reference = {
        "seed": 42,
        "data_identity": {
            "validation_raw_X_and_y_exact_equal": bool(np.array_equal(e7_42["Xv"], Xv_e8) and np.array_equal(e7_42["yv"], yv_e8)),
            "test_raw_X_and_y_exact_equal": bool(np.array_equal(e7_42["Xte"], Xte_e8) and np.array_equal(e7_42["yte"], yte_e8)),
            "train_raw_X_and_y_exact_equal": bool(np.array_equal(e7_42["Xtr"], Xtr_e8) and np.array_equal(e7_42["ytr"], ytr_e8)),
            "train_feature_label_exact_overlap_rows": len(set(per_row_hashes(e7_42["Xtr"], e7_42["ytr"])) & set(per_row_hashes(Xtr_e8, ytr_e8))),
            "train_support_E7": {name: int(np.sum(e7_42["ytr"] == i)) for i, name in enumerate(names)},
            "train_support_E8": {name: int(np.sum(ytr_e8 == i)) for i, name in enumerate(names)},
            "E7_train_encoded_hash": e7_seed_manifest["split_hashes"].get("Ztr"),
            "E8_train_encoded_hash": __import__("hashlib").sha256(np.ascontiguousarray(Ztr_e8).tobytes()).hexdigest(),
            "E7_validation_encoded_hash": e7_seed_manifest["split_hashes"].get("Zv"),
            "E8_validation_encoded_hash": __import__("hashlib").sha256(np.ascontiguousarray(Zv_e8).tobytes()).hexdigest(),
            "E7_test_encoded_hash": e7_seed_manifest["split_hashes"].get("Zte"),
            "E8_test_encoded_hash": __import__("hashlib").sha256(np.ascontiguousarray(Zte_e8).tobytes()).hexdigest(),
            "validation_encoded_exact_equal": bool(np.array_equal(e7_42["Zv"], Zv_e8)),
            "test_encoded_exact_equal": bool(np.array_equal(e7_42["Zte"], Zte_e8)),
        },
        "partition": {
            "indices_identical": e7_part == e8_part,
            "sizes_E7": [len(x) for x in e7_part], "sizes_E8": [len(x) for x in e8_part],
            "sample_weight_E7": [len(x) / 600 for x in e7_part],
            "sample_weight_E8": [len(x) / 600 for x in e8_part],
        },
        "nystrom": {
            "E7_landmark_hash": e7_seed_manifest["landmarks_sha256"],
            "E8_landmark_hash": e8_manifest["landmark_sha256"],
            "landmarks_equal": bool(np.array_equal(e7_42["landmarks"], e8_state.support_vectors)),
            "E7_transform_hash": e7_seed_manifest["nystrom_transform_sha256"],
            "E8_transform_hash": __import__("hashlib").sha256(np.ascontiguousarray(e8_transform).tobytes()).hexdigest(),
            "transform_equal": bool(np.array_equal(e7_42["transform"], e8_transform)),
        },
        "initialization": {
            "E7_round1_hash_before": str(e7_rounds.iloc[0]["hash_before"]),
            "E8_round1_hash_before": str(e8_initial_hash),
            "initial_state_hash_equal": str(e7_rounds.iloc[0]["hash_before"]) == str(e8_initial_hash),
            "seeded_synthetic_initial_state_rebuild_landmarks_equal": bool(np.array_equal(init.support_vectors, e7_42["landmarks"])),
        },
        "parameters": {
            "E7": e7_manifest["config"], "E8": e8_manifest["config"],
            "same_effective_hyperparameters_except_implementation_fingerprint": all(
                e7_effective.get(k) == e8_effective.get(k)
                for k in e7_effective if k != "implementation_sha256"
            ),
            "implementation_hash_E7": e7_manifest["config"]["implementation_sha256"],
            "implementation_hash_E8": e8_manifest["config"]["implementation_sha256"],
        },
        "metrics": {
            "E7_macro_f1": float(e7_metrics["macro_f1"]),
            "E8_macro_f1": float(e8_metrics["macro_f1"]),
            "difference_E8_minus_E7": float(e8_metrics["macro_f1"] - e7_metrics["macro_f1"]),
            "E7_selected_round": int(np.argmax(e7_rounds["global_val_macro_f1"].to_numpy()) + 1),
            "E8_selected_round": int(np.argmax(e8_rounds["validation_macro_f1"].to_numpy()) + 1),
        },
    }
    (OUT / "e7_e8_reference_comparison.json").write_text(json.dumps(reference, indent=2), encoding="utf-8")
    (OUT / "split_content_audit.json").write_text(json.dumps({
        "e8_seed42": e8_split_audit,
        "e7_archived_splits_by_seed": split_audit_by_seed,
        "source_ids_available": False,
        "source_id_check": "train/validation/test CSV header contains 46 feature columns and label; no record ID column",
        "train_sample_replay_report": train_source,
    }, indent=2), encoding="utf-8")

    # Evaluate how much the known identical val/test row can affect the E8
    # metrics and validation-only checkpoint selection. It is label 7 in both.
    sensitivity = []
    for dirname in ["E8A_clients_3", "E8A_clients_5", "E8A_clients_8",
                    "E8B_train_600", "E8B_train_1200", "E8B_train_2400"]:
        folder = E8_ROOT / dirname
        result = json.loads((folder / "condition_result.json").read_text(encoding="utf-8"))
        n = int(result["n_train"])
        if dirname.startswith("E8A"):
            raw_ix = candidate_ix[600]
        else:
            raw_ix = candidate_ix[n]
        raw_X, raw_y = Xcandidate[raw_ix], yc[raw_ix]
        pre = GlobalPreprocessor(n_components=4, random_state=42)
        ztrain = pre.fit_transform(raw_X)
        zval, ztest = pre.transform(Xv_e8), pre.transform(Xte_e8)
        selected = int(result["validation"]["selected_round"])
        last_cp = checkpoint_state(folder / "checkpoint_round_05.pkl")
        round_summaries = last_cp["round_metrics"]
        round_scores = []
        round_preds = {}
        for rr in range(1, 6):
            state = checkpoint_state(folder / f"checkpoint_round_{rr:02d}.pkl")["global_state"]
            kval, _ = compute_kernel_matrix(zval[[483]], state.support_vectors, show_progress=False)
            ktest, _ = compute_kernel_matrix(ztest[[4736]], state.support_vectors, show_progress=False)
            phi_val = kval @ state.nystrom_transform
            phi_test = ktest @ state.nystrom_transform
            pred_val = int(np.argmax(phi_val @ state.global_coefficients + state.global_bias))
            pred_test = int(np.argmax(phi_test @ state.global_coefficients + state.global_bias))
            round_preds[rr] = {"validation": pred_val, "test": pred_test}
            raw_cm = round_summaries[rr - 1]["global_validation_confusion_matrix"]
            if isinstance(raw_cm, str):
                raw_cm = ast.literal_eval(raw_cm)
            cm_val = np.asarray(raw_cm, dtype=int)
            cm_val_without_dup = cm_val.copy()
            cm_val_without_dup[7, pred_val] -= 1
            round_scores.append(metric_values(cm_val_without_dup)["macro_f1"])
        best_without_val_dup = int(np.argmax(round_scores) + 1)

        test_cm = np.asarray(result["test"]["confusion_matrix"], dtype=int)
        original_test = metric_values(test_cm)
        pred_test = round_preds[selected]["test"]
        test_cm_without_dup = test_cm.copy()
        if test_cm_without_dup[7, pred_test] <= 0:
            raise AssertionError(f"Expected duplicate test row cell absent for {dirname}")
        test_cm_without_dup[7, pred_test] -= 1
        test_without_dup = metric_values(test_cm_without_dup)

        # If checkpoint selection changes, evaluate that validation-selected
        # state on test as a sensitivity result, without using test for selection.
        alternate_test = None
        if best_without_val_dup != selected:
            state = checkpoint_state(folder / f"checkpoint_round_{best_without_val_dup:02d}.pkl")["global_state"]
            kall, _ = compute_kernel_matrix(ztest, state.support_vectors, show_progress=False)
            phi = kall @ state.nystrom_transform
            pred = np.argmax(phi @ state.global_coefficients + state.global_bias, axis=1)
            cm_alt = np.zeros((len(names), len(names)), dtype=int)
            np.add.at(cm_alt, (yte_e8, pred), 1)
            alternate_test = metric_values(cm_alt)
        sensitivity.append({
            "condition": dirname, "known_pair": {"validation_index": 483, "test_index": 4736, "class": names[7]},
            "prediction_validation_test_same_for_each_checkpoint": all(x["validation"] == x["test"] for x in round_preds.values()),
            "predicted_class_by_round": round_preds,
            "selected_validation_round_original": selected,
            "selected_validation_round_after_removing_duplicate_val_row": best_without_val_dup,
            "validation_selection_changed": best_without_val_dup != selected,
            "test_metrics_original": original_test,
            "test_metrics_after_removing_duplicate_test_row": test_without_dup,
            "test_metric_delta_without_duplicate": {k: test_without_dup[k] - original_test[k] for k in original_test},
            "alternate_validation_selected_test_metrics": alternate_test,
        })
    (OUT / "duplicate_metric_sensitivity.json").write_text(json.dumps(sensitivity, indent=2), encoding="utf-8")
    print(json.dumps({"e8_seed42": e8_split_audit["within_split"],
                      "e8_cross": e8_split_audit["cross_split"],
                      "reference": reference}, indent=2))


if __name__ == "__main__":
    main()
