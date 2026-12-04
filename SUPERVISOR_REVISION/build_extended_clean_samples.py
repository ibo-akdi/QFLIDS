"""Build isolated, nested Rare-Class training samples for supervisor checks.

Uses the project's canonical content identity and source ownership priorities.
Writes only below results/supervisor_revision/sample_size_study/data.
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import build_clean_data_protocol as clean_builder
from src.clean_data_protocol import apportion_targets, load_clean_split, validate_disjoint_splits

SEEDS = (42, 123, 2026, 31415, 27182)
SIZES = (600, 1200, 2400, 4800)
OUT = ROOT / "results/supervisor_revision/sample_size_study/data_attempt02"
STREAM = "rare_class_enriched"


def digest_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def encode_pick(pick: dict[int, tuple[str, str]]) -> dict:
    return {int(i): (str(fid), str(label)) for i, (fid, label) in pick.items()}


def artifact_rows(protocol: str, seed: int, split: str) -> dict[int, tuple[str, str]]:
    manifest_path = ROOT / "results/clean_data_validation" / protocol / f"seed_{seed}/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    indices = manifest["selected_samples"][split]["selected_source_row_indices_excluding_header"]
    X, labels, ids, _names, _ = load_clean_split(manifest_path.parent / f"{split}.npz")
    if len(indices) != len(X):
        raise RuntimeError(f"Clean artifact row-index length mismatch for {protocol}/{seed}/{split}")
    return {int(i): (str(fid), str(label)) for i, fid, label in zip(indices, ids, labels)}


def nested_train_choices(conn, seed: int, counts: dict[str, int]) -> dict[int, dict[int, tuple[str, str]]]:
    base, base_targets = clean_builder.choose_rows(
        conn, STREAM, seed, "train", counts, 600, 10
    )
    base = encode_pick(base)
    by_label = Counter(label for _fid, label in base.values())
    targets = {size: apportion_targets(counts, size, 10, seed) for size in SIZES}
    for size in SIZES:
        if any(targets[size].get(label, 0) < by_label.get(label, 0) for label in counts):
            raise RuntimeError(f"Nested quotas would remove a base-training row, seed={seed}, n={size}")

    candidate_arrays = clean_builder.CANDIDATE_CACHE["train"]
    additions_by_label: dict[str, list[tuple[int, str]]] = {}
    for label in sorted(counts):
        array = candidate_arrays[label]
        excluded = {idx for idx, (fid, raw) in base.items() if raw == label}
        remaining = [(int(row["row_index"]), bytes(row["feature_id"]).hex())
                     for row in array if int(row["row_index"]) not in excluded]
        key = hashlib.sha256(f"supervisor-nested-train-v1|{seed}|{label}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(key[:8], "little"))
        order = rng.permutation(len(remaining))
        additions_by_label[label] = [remaining[int(j)] for j in order]

    result: dict[int, dict[int, tuple[str, str]]] = {}
    for size in SIZES:
        chosen = dict(base)
        for label in sorted(counts):
            need = targets[size].get(label, 0) - by_label.get(label, 0)
            if need < 0 or need > len(additions_by_label[label]):
                raise RuntimeError(f"Insufficient nested additions for {seed}/{size}/{label}")
            for row_index, fid_hex in additions_by_label[label][:need]:
                chosen[row_index] = (fid_hex, label)
        if len(chosen) != size:
            raise RuntimeError(f"Nested train sample size mismatch: {seed}/{size}/{len(chosen)}")
        result[size] = chosen
    if any(not set(result[a]).issubset(result[b]) for a, b in zip(SIZES, SIZES[1:])):
        raise RuntimeError(f"Training subsets are not nested for seed {seed}")
    return result


def main() -> None:
    db = OUT / "source_identity_scan.sqlite"
    if OUT.exists():
        existing = {p.name for p in OUT.iterdir()}
        if existing != {"source_identity_scan.sqlite"} or (OUT / "data_manifest.json").exists():
            raise FileExistsError(f"Refusing to overwrite isolated data output: {OUT}")
    else:
        OUT.mkdir(parents=True, exist_ok=False)
    source_manifest = {}
    for split, path in clean_builder.SPLIT_PATHS.items():
        source_manifest[split] = {
            "path": str(path.resolve()), "size_bytes": path.stat().st_size,
            "sha256": clean_builder.sha256_file(path),
            "sha256_provenance": "computed_by_supervisor_extension_builder",
        }
    if db.exists():
        source_manifest["reuse_scan"] = True
    scan = clean_builder.source_scan(db, source_manifest)
    conn = scan.pop("db_connection")
    if scan["conflicting_label_feature_groups"]:
        conn.close()
        raise RuntimeError("Conflicting labels for identical canonical feature vectors")

    plans = {split: {} for split in ("train", "validation", "test")}
    seed_plan = {}
    for seed in SEEDS:
        train_sizes = nested_train_choices(
            conn, seed, scan["retained_clean_group_support_by_owner_and_raw_label"]["train"]
        )
        if seed in (42, 123, 2026):
            # Preserve the established E1 holdouts exactly for existing seeds.
            validation = artifact_rows("rare_class", seed, "validation")
            test = artifact_rows("rare_class", seed, "test")
            e1_train = artifact_rows("rare_class", seed, "train")
            if {v[0] for v in e1_train.values()} != {v[0] for v in train_sizes[600].values()}:
                conn.close()
                raise RuntimeError(f"New 600-row base differs from existing E1 seed {seed}; stopping")
        else:
            validation, _ = clean_builder.choose_rows(
                conn, STREAM, seed, "validation",
                scan["retained_clean_group_support_by_owner_and_raw_label"]["validation"], 1000, 20
            )
            test, _ = clean_builder.choose_rows(
                conn, STREAM, seed, "test",
                scan["retained_clean_group_support_by_owner_and_raw_label"]["test"], 5000, 100
            )
            validation, test = encode_pick(validation), encode_pick(test)
        seed_plan[seed] = {"train": train_sizes, "validation": validation, "test": test}
        for size in SIZES:
            key = ("supervisor_nested_rare_class", seed, size)
            plans["train"][key] = train_sizes[size]
            plans["validation"][key] = validation
            plans["test"][key] = test

    rows_by_key, verified_rows = clean_builder.materialize_selected(source_manifest, scan, plans)
    features = scan["feature_names"]
    summary = {
        "status": "BUILDING", "seeds": list(SEEDS), "training_sizes": list(SIZES),
        "validation_size": 1000, "test_size": 5000,
        "source_manifest": source_manifest,
        "source_split_overlap_unique_feature_groups": scan["overlap_unique_feature_groups"],
        "source_within_split_duplicate_excess_rows": scan["within_source_duplicate_excess_rows"],
        "source_conflicting_label_feature_groups": scan["conflicting_label_feature_groups"],
        "source_rows_reverified": verified_rows,
        "split_priority": list(clean_builder.SPLIT_PRIORITY),
        "identity_definition": "SHA256(ordered feature schema + canonical little-endian float64 feature vector); labels checked separately",
        "raw_feature_names": features,
        "samples": {},
        "preprocessing_fit_policy": "GlobalPreprocessor fit independently on each train subset only; validation/test transform only",
        "event_level_identity": "NOT_AVAILABLE",
        "models_trained": False,
    }
    for seed in SEEDS:
        summary["samples"][str(seed)] = {}
        for size in SIZES:
            key = ("supervisor_nested_rare_class", seed, size)
            split_rows = rows_by_key[key]
            arrays = {}
            metadata = {"seed": seed, "train_size": size,
                        "sampling_protocol": "Rare-Class Clean, nested train subsets",
                        "source_sha256": {k: source_manifest[k]["sha256"] for k in clean_builder.SPLIT_PATHS},
                        "sampled_support_by_raw_label": {}}
            for split in ("train", "validation", "test"):
                records = sorted(split_rows[split].items())
                X = np.asarray([rec[1][0] for rec in records], dtype=np.float64)
                labels = np.asarray([rec[1][1] for rec in records], dtype=str)
                ids = np.asarray([rec[1][2] for rec in records], dtype=str)
                arrays[f"X_{split}"] = X
                arrays[f"raw_labels_{split}"] = labels
                arrays[f"feature_ids_{split}"] = ids
                metadata["sampled_support_by_raw_label"][split] = dict(Counter(labels.tolist()))
            validate_disjoint_splits({
                split: (arrays[f"X_{split}"], arrays[f"raw_labels_{split}"])
                for split in ("train", "validation", "test")
            })
            path = OUT / f"seed{seed}_train{size}.npz"
            np.savez_compressed(path, **arrays)
            metadata["artifact_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            metadata["split_sizes"] = {k: int(len(arrays[f"X_{k}"])) for k in ("train","validation","test")}
            metadata["disjoint_exact_feature_content"] = True
            meta_path = path.with_suffix(".manifest.json")
            meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
            summary["samples"][str(seed)][str(size)] = metadata
    summary["status"] = "COMPLETED"
    (OUT / "data_manifest.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    conn.close()
    db.unlink(missing_ok=True)
    print(json.dumps({"status": summary["status"], "seeds": list(SEEDS),
                      "sizes": list(SIZES), "output": str(OUT),
                      "verified_rows": verified_rows,
                      "split_overlap": scan["overlap_unique_feature_groups"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
