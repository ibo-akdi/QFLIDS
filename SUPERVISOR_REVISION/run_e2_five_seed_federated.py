"""Isolated E2 federated extension for supervisor seeds 31415 and 27182.

This driver deliberately runs only the two frozen federated aggregation arms;
it does not execute or retrain any centralized comparison.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import pickle
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CATEGORIES, load_config
from src.data_pipeline import GlobalPreprocessor, encode_labels
from src.clean_e2_runner import _validate_partition

SEEDS = (31415, 27182)
ARMS = ("fed_sample", "fed_class_noise")
DATA_DIR = Path("results/supervisor_revision/sample_size_study/data_attempt02")
TEMPLATE_CONFIG = Path("configs/e2_clean_rare_seed123_reference_v2.yaml")
OUTPUT_ROOT = Path("results/supervisor_revision/e2_five_seed_federated")
OUTPUT_ATTEMPTS = {31415: "seed31415_attempt02", 27182: "seed27182_attempt01"}
SAMPLE_MANIFEST = DATA_DIR / "data_manifest.json"
EXPECTED_SIZES = {"train": 600, "validation": 1000, "test": 5000}
SPLIT_FIELDS = {
    "train": ("X_train", "raw_labels_train", "feature_ids_train"),
    "validation": ("X_validation", "raw_labels_validation", "feature_ids_validation"),
    "test": ("X_test", "raw_labels_test", "feature_ids_test"),
}


class ReadinessError(RuntimeError):
    pass


def standardize_locality_metrics(value: Any, path: str = "") -> Any:
    """Encode the unused locality-mode infinite DP budget as JSON null only."""
    if isinstance(value, dict):
        output = {}
        for key, item in value.items():
            if key == "dp_epsilon" and isinstance(item, (float, np.floating)) and np.isinf(item):
                output[key] = None
            else:
                output[key] = standardize_locality_metrics(item, f"{path}.{key}")
        return output
    if isinstance(value, list):
        return [standardize_locality_metrics(item, f"{path}[{i}]") for i, item in enumerate(value)]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        raise ReadinessError(f"Non-finite value in metric payload at {path}")
    if isinstance(value, np.generic):
        return value.item()
    return value


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def validate_arrays(arrays: dict[str, np.ndarray], feature_names: list[str]) -> dict[str, Any]:
    """Validate split shapes, labels, and exact-feature identities without fitting."""
    if len(feature_names) != 46:
        raise ReadinessError("Expected exactly 46 raw feature names")
    ids: dict[str, set[str]] = {}
    supports: dict[str, dict[str, int]] = {}
    encoded: dict[str, np.ndarray] = {}
    class_names = None
    for split, size in EXPECTED_SIZES.items():
        xkey, lkey, ikey = SPLIT_FIELDS[split]
        x, labels, feature_ids = arrays[xkey], np.asarray(arrays[lkey], dtype=str), arrays[ikey]
        if x.shape != (size, 46) or len(labels) != size or len(feature_ids) != size:
            raise ReadinessError(f"Unexpected {split} shape or row count")
        if not np.isfinite(x).all():
            raise ReadinessError(f"Non-finite raw feature in {split}")
        id_values = [str(v) for v in feature_ids]
        if len(set(id_values)) != size:
            raise ReadinessError(f"Duplicate feature identity within {split}")
        ids[split] = set(id_values)
        y, _, names = encode_labels(labels, task="multiclass")
        if class_names is None:
            class_names = names
        elif class_names != names:
            raise ReadinessError("Label encoding class order changed across splits")
        supports[split] = {name: int(np.sum(y == i)) for i, name in enumerate(names)}
        encoded[split] = y
    overlaps = {
        "train-validation": len(ids["train"] & ids["validation"]),
        "train-test": len(ids["train"] & ids["test"]),
        "validation-test": len(ids["validation"] & ids["test"]),
    }
    if any(overlaps.values()):
        raise ReadinessError("Clean split identities overlap")
    if class_names != CATEGORIES:
        raise ReadinessError("Fixed nine-class label order mismatch")
    return {"sizes": EXPECTED_SIZES.copy(), "supports": supports, "overlaps": overlaps,
            "class_names": class_names, "encoded_labels": encoded,
            "feature_identity_sha256": {
                split: hashlib.sha256("\n".join(sorted(values)).encode("utf-8")).hexdigest()
                for split, values in ids.items()
            }}


def validate_protocol(seed: int, *, root: Path = ROOT) -> dict[str, Any]:
    if int(seed) not in SEEDS:
        raise ReadinessError("Only supervisor extension seeds 31415 and 27182 are allowed")
    root = Path(root).resolve(strict=True)
    data_dir = root / DATA_DIR
    root_manifest_path = data_dir / "data_manifest.json"
    item_manifest_path = data_dir / f"seed{seed}_train600.manifest.json"
    npz_path = data_dir / f"seed{seed}_train600.npz"
    for path in (root_manifest_path, item_manifest_path, npz_path):
        if not path.is_file():
            raise ReadinessError(f"Required clean data artifact missing: {path}")
    root_manifest = json.loads(root_manifest_path.read_text(encoding="utf-8"))
    item_manifest = json.loads(item_manifest_path.read_text(encoding="utf-8"))
    if root_manifest.get("status") != "COMPLETED" or seed not in root_manifest.get("seeds", []):
        raise ReadinessError("Supervisor sample manifest status/seed mismatch")
    if root_manifest.get("validation_size") != 1000 or root_manifest.get("test_size") != 5000:
        raise ReadinessError("Supervisor sample manifest holdout sizes differ from E2")
    if item_manifest.get("seed") != seed or item_manifest.get("train_size") != 600:
        raise ReadinessError("Per-seed manifest identity differs from requested E2 seed")
    if item_manifest.get("split_sizes") != EXPECTED_SIZES:
        raise ReadinessError("Per-seed clean split sizes differ from E2 protocol")
    if item_manifest.get("disjoint_exact_feature_content") is not True:
        raise ReadinessError("Per-seed manifest does not certify split disjointness")
    actual_npz_sha = sha256_file(npz_path)
    indexed = root_manifest["samples"][str(seed)]["600"]
    if (item_manifest.get("artifact_sha256") != actual_npz_sha
            or indexed.get("artifact_sha256") != actual_npz_sha):
        raise ReadinessError("NPZ SHA-256 differs from per-seed/root data manifests")
    source_hashes = {k: root_manifest["source_manifest"][k]["sha256"]
                     for k in ("train", "validation", "test")}
    if item_manifest.get("source_sha256") != source_hashes:
        raise ReadinessError("Source data fingerprints differ from the validated package manifest")
    feature_names = root_manifest.get("raw_feature_names", [])
    with np.load(npz_path, allow_pickle=False) as z:
        arrays = {key: z[key].copy() for fields in SPLIT_FIELDS.values() for key in fields}
    stats = validate_arrays(arrays, feature_names)
    for split, (_, labels_key, _) in SPLIT_FIELDS.items():
        recorded = item_manifest["sampled_support_by_raw_label"][split]
        observed = {str(name): int(np.sum(arrays[labels_key] == name))
                    for name in np.unique(arrays[labels_key])}
        if observed != recorded:
            raise ReadinessError(f"Raw label support differs from manifest in {split}")
    cfg_path = root / TEMPLATE_CONFIG
    raw_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    cfg = load_config(str(cfg_path))
    expected = {
        "clients": cfg.federated.n_clients == 3,
        "rounds": cfg.federated.n_rounds == 5,
        "all_clients": cfg.federated.client_fraction == 1.0,
        "iid_stratified": cfg.federated.partition_type == "iid",
        "optimizer": cfg.federated.optimizer == "sgd",
        "local_epochs": cfg.federated.local_epochs == 3,
        "learning_rate": cfg.federated.learning_rate == 0.20,
        "regularization": cfg.federated.regularization == 0.20,
        "multiclass": cfg.federated.multiclass_strategy == "crammer_singer",
        "rank": cfg.federated.n_nystrom_landmarks == 16,
        "synthetic": cfg.federated.landmark_source == "synthetic",
        "subsample": cfg.federated.kernel_subsample == 64,
        "class_weight": cfg.svm.class_weight == "balanced" and cfg.svm.C == 5.0,
        "proximal_mu_zero": cfg.federated.proximal_mu == 0.0,
        "preprocess": cfg.data.n_pca_components == 4 and cfg.data.pca_random_state == 42,
        "rare_class": cfg.data.clean_protocol == "rare_class" and cfg.data.task == "multiclass",
        "checkpoint_policy": raw_cfg["e2_reference"]["checkpoint_selection"] == {
            "primary": "validation_macro_f1_fixed_9",
            "secondary": "validation_balanced_accuracy",
            "tertiary": "fewer_rounds",
        },
        "arms": raw_cfg["e2_reference"]["aggregation_methods"] == list(ARMS),
    }
    if not all(expected.values()):
        raise ReadinessError("E2 template config is not equivalent to the frozen E2 protocol")
    output = root / OUTPUT_ROOT / OUTPUT_ATTEMPTS[int(seed)]
    if output.exists():
        raise ReadinessError("E2 supervisor output already exists; refusing overwrite/resume")
    y = stats["encoded_labels"]["train"]
    partition = _validate_partition(y, seed=seed)
    return {
        "seed": int(seed), "root": root, "data_npz": npz_path,
        "data_manifest": item_manifest_path, "root_data_manifest": root_manifest_path,
        "data_manifest_sha256": sha256_file(item_manifest_path),
        "root_data_manifest_sha256": sha256_file(root_manifest_path),
        "npz_sha256": actual_npz_sha, "source_sha256": source_hashes,
        "config_path": cfg_path, "config_sha256": sha256_file(cfg_path),
        "raw_config": raw_cfg, "config": cfg,
        "effective_config_sha256": sha256_json({"template_sha256": sha256_file(cfg_path),
                                                   "run_seed": seed, "aggregation_arms": ARMS}),
        "output": output, "stats": stats, "partition": partition,
        "protocol_checks": expected,
    }


def dry_run_report(bundle: dict[str, Any]) -> dict[str, Any]:
    return {"status": "PREFLIGHT_PASS_NOT_RUN", "seed": bundle["seed"],
            "data_npz_sha256": bundle["npz_sha256"],
            "data_manifest_sha256": bundle["data_manifest_sha256"],
            "source_sha256": bundle["source_sha256"],
            "dataset_sizes": bundle["stats"]["sizes"],
            "class_names": bundle["stats"]["class_names"],
            "class_supports": bundle["stats"]["supports"],
            "split_overlaps": bundle["stats"]["overlaps"],
            "partition_method": "iid_stratified",
            "partition_clients": bundle["partition"]["clients"],
            "protocol_checks": bundle["protocol_checks"],
            "aggregation_arms": list(ARMS), "central_comparison": False,
            "output": bundle["output"].relative_to(bundle["root"]).as_posix(),
            "output_created": False, "training_started": False,
            "kernel_computed": False, "historical_cache_used": False}


def execute(bundle: dict[str, Any]) -> dict[str, Any]:
    output: Path = bundle["output"]
    if output.exists():
        raise ReadinessError("Output appeared after preflight; refusing to execute")
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    manifest = {"experiment_id": "E2_supervisor_five_seed_federated_extension",
                "status": "RUNNING", "seed": bundle["seed"],
                "protocol": "rare_class_clean_iid_stratified", "arms": list(ARMS),
                "central_comparison_run": False,
                "template_config_sha256": bundle["config_sha256"],
                "effective_config_sha256": bundle["effective_config_sha256"],
                "data_manifest_sha256": bundle["data_manifest_sha256"],
                "data_npz_sha256": bundle["npz_sha256"],
                "source_sha256": bundle["source_sha256"],
                "split_overlaps": bundle["stats"]["overlaps"],
                "dataset_sizes": bundle["stats"]["sizes"],
                "raw_feature_count": 46, "class_names_order": CATEGORIES,
                "class_supports": bundle["stats"]["supports"],
                "partition_method": "iid_stratified", "partition_seed": bundle["seed"],
                "client_partition": bundle["partition"]["clients"],
                "preprocessing": "RobustScaler -> PCA(4, random_state=42) -> MinMaxScaler([0, pi]); fit train only",
                "optimizer": "SGD", "learning_rate": 0.20, "regularization": 0.20,
                "local_epochs": 3, "rounds": 5, "C": 5.0,
                "class_weight": "balanced", "nystrom_rank": 16,
                "kernel_subsample": 64, "landmarks": "synthetic",
                "aggregation_definitions": {
                    "fed_sample": "normalized client sample-count weights",
                    "fed_class_noise": "sample count x class coverage^0.5 x structural kernel quality^0.5, normalized",
                },
                "checkpoint_selection": {"primary": "validation fixed-9 Macro-F1",
                                         "secondary": "validation Balanced Accuracy",
                                         "tie": "earlier round", "test_used": False},
                "legacy_cache_used": False, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    try:
        cfg = copy.deepcopy(bundle["config"])
        seed = bundle["seed"]
        cfg.data.random_seed = seed
        cfg.federated.random_seed = seed
        cfg.svm.random_state = seed
        raw_snapshot = copy.deepcopy(bundle["raw_config"])
        raw_snapshot["seeds"] = [seed]
        raw_snapshot["data"]["random_seed"] = seed
        raw_snapshot["svm"]["random_state"] = seed
        raw_snapshot["federated"]["random_seed"] = seed
        (output / "config_snapshot.yaml").write_text(
            yaml.safe_dump(raw_snapshot, sort_keys=False, allow_unicode=True), encoding="utf-8")
        data = np.load(bundle["data_npz"], allow_pickle=False)
        arrays = {key: data[key].copy() for fields in SPLIT_FIELDS.values() for key in fields}
        stats = validate_arrays(arrays, bundle["raw_config"].get("raw_feature_names",
                                    json.loads(bundle["root_data_manifest"].read_text(encoding="utf-8"))["raw_feature_names"]))
        y = stats["encoded_labels"]
        prep = GlobalPreprocessor(n_components=4, angle_min=0.0,
                                  angle_max=3.14159265358979, random_state=42)
        Xenc = {
            "train": prep.fit_transform(arrays["X_train"]),
            "validation": None,
            "test": None,
        }
        Xenc["validation"] = prep.transform(arrays["X_validation"])
        Xenc["test"] = prep.transform(arrays["X_test"])
        prep_path = output / "preprocessor.pkl"
        with prep_path.open("xb") as f:
            pickle.dump(prep, f, protocol=pickle.HIGHEST_PROTOCOL)
            f.flush(); os.fsync(f.fileno())
        preprocessor_sha = sha256_file(prep_path)
        partition = bundle["partition"]
        client_data = [(Xenc["train"][ix], y["train"][ix])
                       for ix in partition["indices"]]
        arm_results: dict[str, Any] = {}
        arm_provenance: dict[str, Any] = {}
        first_state_hash = None
        from src.federation import run_federated_experiment
        from src.clean_e2_runner import (
            resolve_checkpoint_dataset_fingerprint,
            resolve_final_test_state_provenance,
            validate_checkpoint_kernel_provenance,
            validate_selected_checkpoint,
        )
        for aggregation in ARMS:
            random.seed(seed); np.random.seed(seed)
            method_dir = output / aggregation
            method_cfg = copy.deepcopy(cfg.federated)
            method_cfg.aggregation = aggregation
            context = {"supervisor_extension_seed": seed,
                       "data_npz_sha256": bundle["npz_sha256"],
                       "data_manifest_sha256": bundle["data_manifest_sha256"],
                       "effective_config_sha256": bundle["effective_config_sha256"],
                       "partition_hashes": [x["partition_sha256"] for x in partition["clients"]]}
            result = run_federated_experiment(
                client_datasets=client_data,
                X_train_enc=Xenc["train"], y_train=y["train"],
                X_val_enc=Xenc["validation"], y_val=y["validation"],
                X_test_enc=Xenc["test"], y_test=y["test"],
                class_names=CATEGORIES, n_rounds=5, C=5.0,
                aggregation=aggregation, privacy_mode="locality",
                kernel_subsample=64, max_sv=16, landmark_source="synthetic",
                seed=seed, results_dir=str(method_dir), federated_config=method_cfg,
                optimizer="sgd", local_epochs=3, learning_rate=0.20,
                regularization=0.20, multiclass_strategy="crammer_singer",
                angle_min=0.0, angle_max=3.14159265358979,
                select_best_validation_checkpoint=True,
                validation_tiebreak_balanced_accuracy=True,
                best_checkpoint_path=str(method_dir / "selected_validation_checkpoint.pkl"),
                checkpoint_every=1, checkpoint_context=context)
            child_manifest = json.loads((method_dir / "experiment_manifest.json").read_text(encoding="utf-8"))
            rounds = result.get("round_metrics", [])
            if len(rounds) != 5:
                raise ReadinessError(f"{aggregation} did not complete five rounds")
            state_start = rounds[0].get("hash_before")
            if first_state_hash is None:
                first_state_hash = state_start
            elif state_start != first_state_hash:
                raise ReadinessError("Aggregation arms did not share identical initial state")
            cp_path = method_dir / "selected_validation_checkpoint.pkl"
            state_prov = resolve_final_test_state_provenance(result)
            if not state_prov["selected_state_matches_final_test_state"]:
                raise ReadinessError("Selected/final test model state mismatch")
            dataset_fp = resolve_checkpoint_dataset_fingerprint(result, child_manifest)
            cp_sha, cp_payload = validate_selected_checkpoint(
                cp_path, expected_round=result["best_validation_round"],
                expected_state_hash=result["selected_validation_state_hash"],
                expected_context=context, expected_dataset_fingerprint=dataset_fp)
            validate_checkpoint_kernel_provenance(cp_payload, child_manifest)
            arm_provenance[aggregation] = {
                "partition_hashes": [x["partition_sha256"] for x in partition["clients"]],
                "landmark_sha256": child_manifest.get("landmark_sha256"),
                "nystrom_transform_sha256": child_manifest.get("nystrom_transform_sha256"),
                "initial_state_hash": state_start,
            }
            arm_results[aggregation] = {
                "validation_selected_round": result["best_validation_round"],
                "validation_macro_f1_fixed_9": result["best_validation_macro_f1"],
                "validation_balanced_accuracy": result["best_validation_balanced_accuracy"],
                "test_metrics": standardize_locality_metrics(result["test_metrics"]),
                "selected_model_state_hash": state_prov["selected_model_state_hash"],
                "final_test_model_state_hash": state_prov["final_test_model_state_hash"],
                "selected_state_matches_final_test_state": True,
                "checkpoint_sha256": cp_sha,
                "checkpoint_path": str(cp_path.relative_to(output)).replace("\\", "/"),
                "landmark_sha256": child_manifest.get("landmark_sha256"),
                "nystrom_transform_sha256": child_manifest.get("nystrom_transform_sha256"),
                "dataset_fingerprint_sha256": dataset_fp,
                "round_metrics": [{
                    "round": row.get("round"), "global_state_before_hash": row.get("hash_before"),
                    "global_state_after_hash": row.get("hash_after"),
                    "global_state_delta_l2_norm": row.get("model_delta_norm"),
                    "validation_macro_f1_fixed_9": row.get("global_val_macro_f1"),
                    "validation_balanced_accuracy": row.get("global_val_balanced_accuracy"),
                "checkpoint_path": f"{aggregation}/checkpoint_round_{int(row.get('round')):02d}.pkl",
                } for row in rounds],
                "runtime_sec": result.get("total_time_sec"),
                "communication_bytes": result.get("total_comm_bytes"),
            }
        if any(len(arm_provenance[a]["partition_hashes"]) != 3 for a in ARMS):
            raise ReadinessError("Invalid arm partition provenance")
        if any(arm_provenance[ARMS[0]][k] != arm_provenance[ARMS[1]][k]
               for k in ("partition_hashes", "landmark_sha256", "nystrom_transform_sha256", "initial_state_hash")):
            raise ReadinessError("Aggregation arms failed shared-provenance verification")
        (output / "results.json").write_text(json.dumps({
            "aggregation_results": arm_results,
            "shared_provenance": {"partition": partition["clients"],
                                  "landmark_sha256": arm_provenance[ARMS[0]]["landmark_sha256"],
                                  "nystrom_transform_sha256": arm_provenance[ARMS[0]]["nystrom_transform_sha256"],
                                  "initial_state_hash": first_state_hash,
                                  "preprocessor_sha256": preprocessor_sha},
        }, indent=2, allow_nan=False), encoding="utf-8")
        manifest.update({"status": "COMPLETED", "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                         "runtime_sec": time.perf_counter() - started,
                         "preprocessor_sha256": preprocessor_sha,
                         "shared_provenance": arm_provenance[ARMS[0]],
                         "selected_rounds": {a: arm_results[a]["validation_selected_round"] for a in ARMS},
                         "selected_checkpoints": {a: {"path": arm_results[a]["checkpoint_path"],
                                                       "sha256": arm_results[a]["checkpoint_sha256"],
                                                       "state_hash": arm_results[a]["selected_model_state_hash"],
                                                       "matches_test": arm_results[a]["selected_state_matches_final_test_state"]}
                                                   for a in ARMS},
                         "results_sha256": sha256_file(output / "results.json"),
                         "legacy_cache_used": False})
        (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return {"status": "COMPLETED", "seed": seed, "output": str(output), "results": arm_results}
    except Exception as exc:
        manifest.update({"status": "FAILED", "failure_type": type(exc).__name__,
                         "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    try:
        bundle = validate_protocol(args.seed)
        if args.dry_run:
            print(json.dumps(dry_run_report(bundle), indent=2, ensure_ascii=False))
            return 0
        result = execute(bundle)
        print(json.dumps({"status": "COMPLETED", "seed": result["seed"],
                          "output": result["output"], "selected_rounds": {
                              arm: info["validation_selected_round"]
                              for arm, info in result["results"].items()}}, ensure_ascii=False))
        return 0
    except Exception as exc:
        print(json.dumps({"status": "FAILED", "failure_type": type(exc).__name__}, ensure_ascii=False),
              file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

