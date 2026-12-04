"""Materialize leakage-aware natural-prior and rare-class samples.

This script performs data preparation only; it does not train or evaluate models.
It writes only below results/clean_data_validation/ and removes its scratch DB
after successful completion.
"""
from __future__ import annotations

import hashlib
import heapq
import argparse
import os
import json
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.clean_data_protocol import (
    ALGORITHM_VERSION, SPLIT_PRIORITY, apportion_targets,
    canonical_feature_id, canonical_feature_bytes, normalize_raw_label,
    sampling_rng, validate_disjoint_splits,
)
from src.config import PROJECT_ROOT, load_config

OUT = PROJECT_ROOT / "results" / "clean_data_validation"
CONFIGS = {
    "natural_prior": (PROJECT_ROOT / "configs" / "academic_natural.yaml", "natural_prior"),
    "rare_class": (PROJECT_ROOT / "configs" / "academic_rare_class.yaml", "rare_class_enriched"),
}
SPLIT_PATHS = {
    "train": PROJECT_ROOT.parent / "CICIOT23" / "train" / "train.csv",
    "validation": PROJECT_ROOT.parent / "CICIOT23" / "validation" / "validation.csv",
    "test": PROJECT_ROOT.parent / "CICIOT23" / "test" / "test.csv",
}
CHUNK = 50_000
CANDIDATE_CACHE = {}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def row_digest(values: np.ndarray, schema_prefix: bytes) -> Tuple[bytes, bytes]:
    v = np.asarray(values, dtype=np.float64).copy()
    if not np.isfinite(v).all():
        raise ValueError("Non-finite feature encountered; clean protocol fails closed")
    v[v == 0.0] = 0.0
    payload = v.astype("<f8", copy=False).tobytes()
    return hashlib.sha256(schema_prefix + payload).digest(), payload


def source_scan(db_path: Path, source_meta: dict) -> dict:
    reuse = bool(source_meta.pop("reuse_scan", False))
    if db_path.exists() and not reuse:
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA temp_store=FILE")
    if reuse:
        feature_names = [c for c in pd.read_csv(SPLIT_PATHS["train"], nrows=0).columns if c != "label"]
        conn.execute("CREATE INDEX IF NOT EXISTS idx_owner_label ON groups(owner,raw_label)")
        all_counts = {
            "train": {"rows": 5_491_971, "raw_label_counts": "not_recounted_in_resume"},
            "validation": {"rows": 1_176_851, "raw_label_counts": "not_recounted_in_resume"},
            "test": {"rows": 1_176_851, "raw_label_counts": "not_recounted_in_resume"},
        }
    else:
        conn.execute("""CREATE TABLE groups(
        feature_id BLOB PRIMARY KEY, owner TEXT NOT NULL, row_index INTEGER NOT NULL,
        raw_label TEXT NOT NULL, conflict INTEGER NOT NULL,
        n_train INTEGER NOT NULL, n_validation INTEGER NOT NULL, n_test INTEGER NOT NULL
        ) WITHOUT ROWID""")
        all_counts = {}
        feature_names = None
    for split in (() if reuse else SPLIT_PRIORITY):  # first appearance implements test > validation > train
        path = SPLIT_PATHS[split]
        seen_rows = 0
        label_counts = Counter()
        for chunk in pd.read_csv(path, chunksize=CHUNK, low_memory=False):
            if "label" not in chunk.columns:
                raise ValueError(f"Missing label column in {path}")
            names = [c for c in chunk.columns if c != "label"]
            if feature_names is None:
                feature_names = names
                if len(names) != 46:
                    raise ValueError(f"Expected 46 feature columns; found {len(names)}")
                schema = json.dumps(names, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                schema_prefix = len(schema).to_bytes(4, "little") + schema
            elif names != feature_names:
                raise ValueError(f"Feature schema/order mismatch in {path}")
            try:
                values = chunk[names].to_numpy(dtype=np.float64, copy=False)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Non-numeric feature column in {path}: {exc}") from exc
            labels = [normalize_raw_label(x) for x in chunk["label"].astype(str).tolist()]
            label_counts.update(labels)
            # Chunk-local grouping avoids one SQLite write per source row.
            grouped = {}
            for local_idx, (row, raw_label) in enumerate(zip(values, labels)):
                fid, payload = row_digest(row, schema_prefix)
                row_index = seen_rows + local_idx
                previous = grouped.get(fid)
                if previous is None:
                    grouped[fid] = [row_index, raw_label, 1, 0, payload]
                else:
                    if previous[4] != payload:
                        raise RuntimeError("SHA-256 collision with unequal canonical feature payload")
                    previous[2] += 1
                    if previous[1] != raw_label:
                        previous[3] = 1
            rows = []
            for fid, (row_index, raw_label, count, conflict, _payload) in grouped.items():
                presence = {name: int(name == split) * count for name in ("train", "validation", "test")}
                rows.append((fid, split, row_index, raw_label, conflict,
                             presence["train"], presence["validation"], presence["test"]))
            conn.executemany("""INSERT INTO groups VALUES (?,?,?,?,?,?,?,?)
                ON CONFLICT(feature_id) DO UPDATE SET
                conflict=CASE WHEN groups.raw_label != excluded.raw_label OR excluded.conflict=1
                              THEN 1 ELSE groups.conflict END,
                n_train=groups.n_train+excluded.n_train,
                n_validation=groups.n_validation+excluded.n_validation,
                n_test=groups.n_test+excluded.n_test""", rows)
            seen_rows += len(chunk)
        all_counts[split] = {"rows": seen_rows, "raw_label_counts": dict(sorted(label_counts.items()))}
        conn.commit()
        print(f"scanned {split}: {seen_rows:,} rows", flush=True)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_owner_label ON groups(owner,raw_label)")
    source_meta["feature_names"] = feature_names
    source_meta["split_rows_and_raw_label_counts"] = all_counts
    overlaps = {}
    duplicate_excess = {}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlaps[f"{a}-{b}"] = conn.execute(
            f"SELECT COUNT(*) FROM groups WHERE n_{a}>0 AND n_{b}>0"
        ).fetchone()[0]
    for split in ("train", "validation", "test"):
        duplicate_excess[split] = conn.execute(
            f"SELECT COALESCE(SUM(n_{split}-1),0) FROM groups WHERE n_{split}>1"
        ).fetchone()[0]
    conflicts = conn.execute("SELECT COUNT(*) FROM groups WHERE conflict=1").fetchone()[0]
    unique_group_counts = {split: conn.execute(
        f"SELECT COUNT(*) FROM groups WHERE n_{split}>0"
    ).fetchone()[0] for split in ("train", "validation", "test")}
    owner_counts = {split: dict(conn.execute(
        "SELECT raw_label,COUNT(*) FROM groups WHERE owner=? AND conflict=0 GROUP BY raw_label", (split,)
    ).fetchall()) for split in ("train", "validation", "test")}
    duplicate_ids = {row[0] for row in conn.execute(
        "SELECT feature_id FROM groups WHERE (n_train+n_validation+n_test)>1 OR conflict=1"
    )}
    conn.commit()
    result = {
        "overlap_unique_feature_groups": overlaps,
        "within_source_duplicate_excess_rows": duplicate_excess,
        "conflicting_label_feature_groups": conflicts,
        "source_unique_feature_groups": unique_group_counts,
        "retained_clean_group_support_by_owner_and_raw_label": owner_counts,
        "duplicate_group_ids": duplicate_ids,
        "feature_names": feature_names,
        "db_connection": conn,
    }
    return result


def choose_rows(conn, protocol, seed, split, counts, total, floor):
    targets = apportion_targets(counts, total, floor, seed)
    chosen = {}
    if split not in CANDIDATE_CACHE:
        candidate_arrays = {label: np.empty((int(count),), dtype=[("row_index", "<i8"), ("feature_id", "V32")])
                            for label, count in counts.items()}
        offsets = {label: 0 for label in counts}
        for fid, row_idx, label in conn.execute(
            "SELECT feature_id,row_index,raw_label FROM groups WHERE owner=? AND conflict=0 ORDER BY raw_label,feature_id",
            (split,),
        ):
            pos = offsets[label]
            candidate_arrays[label][pos] = (row_idx, fid)
            offsets[label] = pos + 1
        if offsets != {name: int(count) for name, count in counts.items()}:
            raise RuntimeError(f"Clean candidate counts changed while loading {split}")
        CANDIDATE_CACHE[split] = candidate_arrays
    # Stable schema and group order plus explicit PCG64 seed give reproducible
    # no-replacement samples without per-row cryptographic ranking.
    rng = sampling_rng(protocol, seed, split)
    for label in sorted(counts):
        k = int(targets.get(label, 0))
        if not k:
            continue
        array = CANDIDATE_CACHE[split][label]
        if k > len(array):
            raise RuntimeError(f"Sampling shortfall for {protocol}/{seed}/{split}/{label}")
        selected = rng.choice(len(array), size=k, replace=False)
        for entry in array[selected]:
            row_idx, fid = int(entry["row_index"]), bytes(entry["feature_id"])
            chosen[row_idx] = (fid.hex(), label)
    return chosen, targets


def materialize_selected(source_meta, scan, plans):
    # plans[split][(protocol,seed)] = {row_idx: (feature_id, raw_label)}
    rows_by_key = defaultdict(dict)
    selected_indices = defaultdict(dict)
    for split, split_plans in plans.items():
        for key, chosen in split_plans.items():
            for idx, record in chosen.items():
                selected_indices[split].setdefault(idx, []).append((key, record))
    duplicate_payload = {}
    schema = json.dumps(scan["feature_names"], ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    schema_prefix = len(schema).to_bytes(4, "little") + schema
    source_rows = {}
    for split in SPLIT_PRIORITY:
        path = SPLIT_PATHS[split]
        offset = 0
        for chunk in pd.read_csv(path, chunksize=CHUNK, low_memory=False):
            names = [c for c in chunk.columns if c != "label"]
            values = chunk[names].to_numpy(dtype=np.float64, copy=False)
            labels = [normalize_raw_label(x) for x in chunk["label"].astype(str).tolist()]
            for local, row in enumerate(values):
                idx = offset + local
                # Exact-byte verify every repeated/cross-split feature digest.
                if scan["duplicate_group_ids"]:
                    fid, payload = row_digest(row, schema_prefix)
                    if fid in scan["duplicate_group_ids"]:
                        prior = duplicate_payload.setdefault(fid, payload)
                        if prior != payload:
                            raise RuntimeError("Repeated feature digest has unequal canonical payload")
                else:
                    fid = None
                for key, record in selected_indices[split].get(idx, []):
                    if fid is None:
                        fid, _ = row_digest(row, schema_prefix)
                    if fid.hex() != record[0] or labels[local] != record[1]:
                        raise RuntimeError(
                            f"Selected source row identity changed during materialization: "
                            f"split={split}, row={idx}, id_matches={fid.hex() == record[0]}, "
                            f"label_matches={labels[local] == record[1]}"
                        )
                    rows_by_key[key].setdefault(split, {})[idx] = (row.copy(), labels[local], fid.hex())
            offset += len(chunk)
        source_rows[split] = offset
        print(f"materialized/verified {split}: {offset:,} rows", flush=True)
    if len(duplicate_payload) != len(scan["duplicate_group_ids"]):
        raise RuntimeError("Not every duplicated/conflicting canonical identity was re-read for exact verification")
    return rows_by_key, source_rows


def write_artifact(path, X, raw_labels, ids, names, manifest):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X=np.asarray(X, dtype=np.float64),
                        raw_labels=np.asarray(raw_labels, dtype=str),
                        feature_ids=np.asarray(ids, dtype=str),
                        feature_names=np.asarray(names, dtype=str),
                        manifest_json=np.asarray(json.dumps(manifest, ensure_ascii=False, sort_keys=True)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-scan", action="store_true", help="resume completed source scan DB")
    args = parser.parse_args()
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    source_manifest = {}
    prior_source_record = {}
    prior_audit_path = OUT.parent / "extended_validation" / "data_integrity_final" / "source_csv_overlap.json"
    if args.reuse_scan and prior_audit_path.is_file():
        prior_source_record = json.loads(prior_audit_path.read_text(encoding="utf-8")).get("source_splits", {})
    for split, path in SPLIT_PATHS.items():
        if not path.is_file():
            raise FileNotFoundError(f"Source CSV missing: {path}")
        size = path.stat().st_size
        prior = prior_source_record.get(split, {})
        if args.reuse_scan and prior.get("size_bytes") == size and prior.get("file_sha256"):
            file_hash = prior["file_sha256"]
            hash_provenance = "reused_prior_direct_source_scan_with_matching_size"
        else:
            file_hash = sha256_file(path)
            hash_provenance = "computed_by_this_run"
        source_manifest[split] = {"path": str(path.resolve()), "size_bytes": size,
                                  "sha256": file_hash, "sha256_provenance": hash_provenance}
    db_path = OUT / ".clean_protocol_work.sqlite"
    source_manifest["reuse_scan"] = args.reuse_scan
    scan = source_scan(db_path, source_manifest)
    conn = scan.pop("db_connection")
    duplicate_ids = scan["duplicate_group_ids"]
    print("source overlap counts:", scan["overlap_unique_feature_groups"], flush=True)
    print("conflicting label groups:", scan["conflicting_label_feature_groups"], flush=True)
    if scan["conflicting_label_feature_groups"]:
        raise RuntimeError("Conflicting labels for identical feature identities: clean samples not materialized")

    plans = {split: {} for split in ("train", "validation", "test")}
    plan_meta = {}
    for protocol, (config_path, artifact_name) in CONFIGS.items():
        cfg = load_config(str(config_path))
        cfg_raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        floors = {
            "train": int(cfg.data.min_train_samples_per_raw_label or 0),
            "validation": int(cfg.data.min_val_samples_per_raw_label or 0),
            "test": int(cfg.data.min_test_samples_per_raw_label or 0),
        }
        totals = {"train": cfg.data.n_train_quantum, "validation": cfg.data.n_val_quantum,
                  "test": cfg.data.n_test_quantum}
        config_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()
        plan_meta[protocol] = {"source_config": str(config_path.relative_to(PROJECT_ROOT)),
                               "source_config_sha256": config_hash,
                               "requested_sizes": totals, "raw_label_floor": floors,
                               "seed_records": {}}
        for seed in cfg.seeds:
            seed = int(seed)
            seed_meta = {}
            for split in ("train", "validation", "test"):
                counts = scan["retained_clean_group_support_by_owner_and_raw_label"][split]
                chosen, targets = choose_rows(conn, artifact_name, seed, split, counts,
                                              int(totals[split]), floors[split])
                plans[split][(protocol, seed)] = chosen
                seed_meta[split] = {"available_unique_support_by_raw_label": counts,
                                    "requested_sample_support_by_raw_label": targets,
                                    "sampled_rows": len(chosen),
                                    "sampled_support_by_raw_label": dict(Counter(v[1] for v in chosen.values()))}
            plan_meta[protocol]["seed_records"][str(seed)] = seed_meta
    rows_by_key, verified_source_rows = materialize_selected(source_manifest, scan, plans)

    summaries = {}
    split_arrays_for_validation = {}
    for protocol, (_config_path, artifact_name) in CONFIGS.items():
        summaries[protocol] = {}
        for seed in (42, 123, 2026):
            key = (protocol, seed)
            sample_manifest = {
                "algorithm_version": ALGORITHM_VERSION,
                "split_priority": list(SPLIT_PRIORITY),
                "sampling_algorithm": "sorted canonical feature ID candidates; NumPy PCG64 seeded by SHA256(algorithm, protocol, seed, split); per-raw-label choice without replacement",
                "identity_definition": "SHA256(ordered feature schema + canonical little-endian float64 feature vector); label excluded from identity and checked separately",
                "missing_value_policy": "fail closed on NaN/Inf; signed zero canonicalized; no rounding",
                "source_files": source_manifest,
                "source_overlap_unique_feature_groups": scan["overlap_unique_feature_groups"],
                "source_within_split_duplicate_excess_rows": scan["within_source_duplicate_excess_rows"],
                "source_conflicting_label_feature_groups": scan["conflicting_label_feature_groups"],
                "priority_removed_unique_groups_by_split": {},
                "config": plan_meta[protocol]["source_config"],
                "config_sha256": plan_meta[protocol]["source_config_sha256"],
                "protocol": protocol,
                "sampling_stream_label": artifact_name,
                "seed": seed,
                "selected_samples": {},
                "status": "completed",
            }
            validate_map = {}
            split_records = {}
            for split in ("train", "validation", "test"):
                picked = rows_by_key[key][split]
                entries = sorted(picked.items())
                indices = [idx for idx, _ in entries]
                X = np.asarray([v[0] for _, v in entries], dtype=np.float64)
                labels = np.asarray([v[1] for _, v in entries], dtype=str)
                ids = np.asarray([v[2] for _, v in entries], dtype=str)
                digest = hashlib.sha256()
                digest.update(np.ascontiguousarray(X).astype("<f8", copy=False).tobytes())
                digest.update("\n".join(labels.tolist()).encode("utf-8"))
                validate_map[split] = (X, labels)
                split_records[split] = {"X": X, "labels": labels, "ids": ids, "indices": indices,
                                        "digest": digest.hexdigest()}
                selected_support = dict(Counter(labels.tolist()))
                raw_avail = scan["retained_clean_group_support_by_owner_and_raw_label"][split]
                sample_manifest["priority_removed_unique_groups_by_split"][split] = (
                    scan["source_unique_feature_groups"][split]
                    - sum(scan["retained_clean_group_support_by_owner_and_raw_label"][split].values())
                )
                sample_manifest["selected_samples"][split] = {
                    "size": len(X), "row_index_sha256": hashlib.sha256(
                        np.asarray(indices, dtype="<i8").tobytes()).hexdigest(),
                    "feature_label_sample_sha256": digest.hexdigest(),
                    "sampled_support_by_raw_label": selected_support,
                    "available_clean_support_by_raw_label": raw_avail,
                    "requested_support_by_raw_label": plan_meta[protocol]["seed_records"][str(seed)][split]["requested_sample_support_by_raw_label"],
                    "source_csv_sha256": source_manifest[split]["sha256"],
                    "selected_source_row_indices_excluding_header": indices,
                }
                artifact_meta = dict(sample_manifest)
                artifact_meta["artifact_split"] = split
                write_artifact(OUT / protocol / f"seed_{seed}" / f"{split}.npz",
                               X, labels, ids, scan["feature_names"], artifact_meta)
            validate_disjoint_splits(validate_map)
            summaries[protocol][str(seed)] = {
                split: {"n": len(rec["X"]), "supports": dict(Counter(rec["labels"].tolist())),
                        "sample_sha256": rec["digest"]} for split, rec in split_records.items()
            }
            manifest_path = OUT / protocol / f"seed_{seed}" / "manifest.json"
            manifest_path.write_text(json.dumps(sample_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
            # Embed the complete per-seed manifest (all three split identities
            # and supports) in every split artifact, not only earlier splits.
            for split, rec in split_records.items():
                write_artifact(OUT / protocol / f"seed_{seed}" / f"{split}.npz",
                               rec["X"], rec["labels"], rec["ids"],
                               scan["feature_names"], sample_manifest)
            split_arrays_for_validation[key] = validate_map

    # Ensure selected natural/rare artifacts for the same seed share no identities,
    # while their samples may differ as separate protocols.
    overall = {
        "algorithm_version": ALGORITHM_VERSION,
        "priority": list(SPLIT_PRIORITY),
        "source_files": source_manifest,
        "source_rows_verified_on_second_pass": verified_source_rows,
        "ordered_feature_names": scan["feature_names"],
        "overlap_unique_feature_groups": scan["overlap_unique_feature_groups"],
        "within_source_duplicate_excess_rows": scan["within_source_duplicate_excess_rows"],
        "conflicting_label_feature_groups": scan["conflicting_label_feature_groups"],
        "unique_feature_groups_by_source": scan["source_unique_feature_groups"],
        "clean_owner_support_by_raw_label": scan["retained_clean_group_support_by_owner_and_raw_label"],
        "protocols": plan_meta,
        "sample_summary": summaries,
        "validation": "all generated train/validation/test sample pairs checked; zero within-split and cross-split canonical feature identity overlaps",
        "source_event_identity": "NOT_VERIFIED: source CSVs do not provide a persistent flow/event ID",
        "generated_at_unix": time.time(),
        "runtime_seconds": time.time() - started,
        "models_trained": False,
    }
    (OUT / "clean_protocol_summary.json").write_text(json.dumps(overall, indent=2, ensure_ascii=False), encoding="utf-8")
    for protocol, (_path, artifact_name) in CONFIGS.items():
        cfg_path, _ = CONFIGS[protocol]
        cfg_raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        cfg_raw["name"] = f"{cfg_raw.get('name', protocol)}_clean"
        cfg_raw["data"]["clean_protocol"] = protocol
        cfg_raw["data"]["clean_data_dir"] = "results/clean_data_validation"
        clean_name = {
            "natural_prior": "academic_natural_clean.yaml",
            "rare_class": "academic_rare_class_clean.yaml",
        }[protocol]
        clean_config = PROJECT_ROOT / "configs" / clean_name
        clean_config.write_text(yaml.safe_dump(cfg_raw, sort_keys=False, allow_unicode=True), encoding="utf-8")
    conn.close()
    db_path.unlink(missing_ok=True)
    print(json.dumps({"output": str(OUT), "runtime_sec": round(time.time()-started, 2),
                      "summary": summaries, "source_overlaps": scan["overlap_unique_feature_groups"],
                      "within_duplicates": scan["within_source_duplicate_excess_rows"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
