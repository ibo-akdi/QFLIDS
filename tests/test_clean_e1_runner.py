import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src import clean_e1_runner as runner
from src.clean_data_protocol import canonical_feature_id


def _make_artifact_bundle(tmp_path, sizes=None, feature_count=3, protocol="rare_class"):
    root = Path(tmp_path)
    sizes = sizes or {"train": 2, "validation": 2, "test": 2}
    seed_dir = root / f"results/clean_data_validation/{protocol}/seed_42"
    seed_dir.mkdir(parents=True)
    cfg_dir = root / "configs"
    cfg_dir.mkdir(exist_ok=True)
    gen_cfg = cfg_dir / ("academic_natural.yaml" if protocol == "natural_prior" else "academic_rare_class.yaml")
    gen_cfg.write_text("source config\n", encoding="utf-8")
    gen_hash = runner.sha256_file(gen_cfg)
    feature_names = [f"feature_{i}" for i in range(feature_count)]
    source_files = {}
    for split in sizes:
        source = root / "source" / f"{split}.csv"
        source.parent.mkdir(exist_ok=True)
        source.write_text(f"source {split}\n", encoding="utf-8")
        source_files[split] = {
            "path": str(source), "size_bytes": source.stat().st_size,
            "sha256": runner.sha256_file(source),
        }
    manifest = {
        "algorithm_version": "ciciot-canonical-feature-group-v1",
        "protocol": protocol, "seed": 42, "status": "completed",
        "config": str(Path("configs") / gen_cfg.name), "config_sha256": gen_hash,
        "feature_names": feature_names, "source_files": source_files,
        "selected_samples": {},
    }
    label_pool = ["BenignTraffic", "DDoS-ICMP_Flood", "DoS-UDP_Flood",
                  "Mirai-greeth_flood", "Recon-HostDiscovery", "DNS_Spoofing",
                  "XSS", "DictionaryBruteForce", "Backdoor_Malware"]
    rows_by_split = {}
    global_i = 0
    for split, count in sizes.items():
        # Unique, finite values make all sample/split identities distinct.
        X = np.arange(global_i, global_i + count * feature_count, dtype=np.float64).reshape(count, feature_count)
        global_i += count * feature_count
        available_labels = label_pool[:6] if protocol == "natural_prior" else label_pool
        labels = np.asarray([available_labels[i % len(available_labels)] for i in range(count)], dtype=str)
        ids = np.asarray([canonical_feature_id(row, feature_names) for row in X], dtype=str)
        sample_hash = runner.sample_fingerprint(X, labels)
        manifest["selected_samples"][split] = {
            "size": count, "feature_label_sample_sha256": sample_hash,
            "source_csv_sha256": source_files[split]["sha256"],
            "sampled_support_by_raw_label": {
                label: int(np.count_nonzero(labels == label)) for label in sorted(set(labels.tolist()))
            },
        }
        embedded = {**manifest, "artifact_split": split}
        np.savez_compressed(
            seed_dir / f"{split}.npz", X=X, raw_labels=labels, feature_ids=ids,
            feature_names=np.asarray(feature_names),
            manifest_json=np.asarray(json.dumps(embedded)),
        )
        rows_by_split[split] = (X, labels)
    (seed_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    cfg = SimpleNamespace(
        seeds=[42],
        data=SimpleNamespace(clean_protocol=protocol, clean_data_dir="results/clean_data_validation",
                             n_train_quantum=sizes["train"], n_val_quantum=sizes["validation"],
                             n_test_quantum=sizes["test"], task="multiclass"),
    )
    return root, seed_dir, manifest, cfg, rows_by_split


def test_only_explicit_clean_configs_are_accepted(tmp_path):
    root = Path(tmp_path)
    (root / "configs").mkdir()
    good = root / "configs/academic_rare_class_clean.yaml"
    wrong = root / "configs/academic_natural_clean.yaml"
    good.write_text("", encoding="utf-8")
    wrong.write_text("", encoding="utf-8")
    other = root / "configs/academic_natural.yaml"
    other.write_text("", encoding="utf-8")
    assert runner._config_paths(good, root)[1] == good.resolve()
    assert runner._config_paths(wrong, root)[1] == wrong.resolve()
    with pytest.raises(runner.PreflightError, match="explicit clean configs"):
        runner._config_paths(other, root)


def test_seed_outside_authorized_clean_pilots_is_rejected(tmp_path):
    root, _, _, cfg, _ = _make_artifact_bundle(tmp_path)
    with pytest.raises(runner.PreflightError, match="supports only seeds"):
        runner.validate_clean_artifacts(cfg, 9999, root, expected_sizes={"train": 2, "validation": 2, "test": 2},
                                        expected_features=3, expected_test_support=None)


def test_seed_123_is_supported_but_still_requires_its_own_artifacts(tmp_path):
    root, _, _, cfg, _ = _make_artifact_bundle(tmp_path)
    cfg.seeds = [42, 123, 2026]
    with pytest.raises(runner.PreflightError, match="manifest is missing"):
        runner.validate_clean_artifacts(cfg, 123, root, expected_sizes={"train": 2, "validation": 2, "test": 2},
                                        expected_features=3, expected_test_support=None)


def test_seed_2026_is_supported_but_still_requires_its_own_artifacts(tmp_path):
    root, _, _, cfg, _ = _make_artifact_bundle(tmp_path)
    cfg.seeds = [42, 123, 2026]
    with pytest.raises(runner.PreflightError, match="manifest is missing"):
        runner.validate_clean_artifacts(cfg, 2026, root, expected_sizes={"train": 2, "validation": 2, "test": 2},
                                        expected_features=3, expected_test_support=None)


def test_natural_artifacts_are_loaded_from_natural_prior_and_supports_are_preserved(tmp_path):
    root, seed_dir, _, cfg, _ = _make_artifact_bundle(
        tmp_path, protocol="natural_prior", sizes={"train": 6, "validation": 6, "test": 6}
    )
    bundle = runner.validate_clean_artifacts(
        cfg, 42, root,
        expected_sizes={"train": 6, "validation": 6, "test": 6},
        expected_features=3, expected_test_support=None,
    )
    assert bundle["seed_dir"] == seed_dir
    assert bundle["manifest"]["protocol"] == "natural_prior"
    assert bundle["class_supports"]["train"]["Web"] == 0
    assert bundle["class_supports"]["validation"]["BruteForce"] == 0
    assert bundle["class_supports"]["test"]["Malware"] == 0


def test_natural_manifest_protocol_mismatch_fails_closed(tmp_path):
    root, seed_dir, manifest, cfg, _ = _make_artifact_bundle(
        tmp_path, protocol="natural_prior", sizes={"train": 2, "validation": 2, "test": 2}
    )
    manifest["protocol"] = "rare_class"
    (seed_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(runner.PreflightError, match="protocol or seed"):
        runner.validate_clean_artifacts(
            cfg, 42, root, expected_sizes={"train": 2, "validation": 2, "test": 2},
            expected_features=3, expected_test_support=None,
        )


def test_missing_clean_artifact_fails_closed(tmp_path):
    root, seed_dir, _, cfg, _ = _make_artifact_bundle(tmp_path)
    (seed_dir / "test.npz").unlink()
    with pytest.raises(runner.PreflightError, match="artifact is missing"):
        runner.validate_clean_artifacts(cfg, 42, root, expected_sizes={"train": 2, "validation": 2, "test": 2},
                                        expected_features=3, expected_test_support=None)


def test_manifest_seed_mismatch_fails_closed(tmp_path):
    root, seed_dir, manifest, cfg, _ = _make_artifact_bundle(tmp_path)
    manifest["seed"] = 123
    (seed_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(runner.PreflightError, match="protocol or seed"):
        runner.validate_clean_artifacts(cfg, 42, root, expected_sizes={"train": 2, "validation": 2, "test": 2},
                                        expected_features=3, expected_test_support=None)


def test_sample_fingerprint_mismatch_fails_closed(tmp_path):
    root, seed_dir, manifest, cfg, _ = _make_artifact_bundle(tmp_path)
    manifest["selected_samples"]["train"]["feature_label_sample_sha256"] = "0" * 64
    (seed_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(runner.PreflightError, match="manifest sample identity mismatch"):
        runner.validate_clean_artifacts(cfg, 42, root, expected_sizes={"train": 2, "validation": 2, "test": 2},
                                        expected_features=3, expected_test_support=None)


def test_old_cache_is_never_opened(tmp_path, monkeypatch):
    root, _, _, cfg, _ = _make_artifact_bundle(tmp_path)
    old_cache = root / "results/academic_e1_rare_class_seed42_20261019/data/sampled_splits.npz"
    old_cache.parent.mkdir(parents=True)
    old_cache.write_bytes(b"legacy")
    opened = []
    original = runner.load_clean_split

    def tracked(path):
        opened.append(Path(path).resolve())
        return original(path)

    monkeypatch.setattr(runner, "load_clean_split", tracked)
    runner.validate_clean_artifacts(cfg, 42, root, expected_sizes={"train": 2, "validation": 2, "test": 2},
                                    expected_features=3, expected_test_support=None)
    assert len(opened) == 3
    assert all("clean_data_validation" in str(path) for path in opened)
    assert old_cache.resolve() not in opened


def test_overlap_is_rejected(tmp_path):
    root, seed_dir, manifest, cfg, rows = _make_artifact_bundle(tmp_path)
    # Replace the first validation row with the first train row and update the
    # NPZ identity/digest so the cross-split validation is the failing guard.
    train_x, _ = rows["train"]
    val_x, val_y = rows["validation"]
    val_x = val_x.copy()
    val_x[0] = train_x[0]
    names = manifest["feature_names"]
    labels = val_y.copy()
    ids = np.asarray([canonical_feature_id(row, names) for row in val_x], dtype=str)
    manifest["selected_samples"]["validation"]["feature_label_sample_sha256"] = runner.sample_fingerprint(val_x, labels)
    embedded = {**manifest, "artifact_split": "validation"}
    np.savez_compressed(seed_dir / "validation.npz", X=val_x, raw_labels=labels, feature_ids=ids,
                        feature_names=np.asarray(names), manifest_json=np.asarray(json.dumps(embedded)))
    (seed_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Cross-split overlap"):
        runner.validate_clean_artifacts(cfg, 42, root, expected_sizes={"train": 2, "validation": 2, "test": 2},
                                        expected_features=3, expected_test_support=None)


def test_output_path_must_be_new_and_inside_clean_root(tmp_path):
    root = Path(tmp_path)
    safe = root / "results/clean_revalidation/e1_rare_seed42"
    assert runner.validate_output_path(safe, root) == safe.resolve()
    safe.mkdir(parents=True)
    with pytest.raises(runner.PreflightError, match="already exists"):
        runner.validate_output_path(safe, root)
    with pytest.raises(runner.PreflightError, match="below"):
        runner.validate_output_path(root / "results/academic_e1", root)


def test_dry_run_does_not_train_or_create_output(tmp_path, monkeypatch, capsys):
    root = Path(tmp_path)
    output = root / "results/clean_revalidation/e1_rare_seed42"
    stub = {
        "project_root": root,
        "config_path": root / "configs/academic_rare_class_clean.yaml",
        "config_sha256": "x", "seed_dir": root / "results/clean_data_validation/rare_class/seed_42",
        "artifact_sha256": {}, "sample_sha256": {}, "source_sha256": {},
        "class_supports": {"train": {}, "validation": {}, "test": {}},
        "overlaps": {"train-validation": 0, "train-test": 0, "validation-test": 0},
        "output_path": output,
        "seed": 42,
        "protocol": "rare_class",
    }
    monkeypatch.setattr(runner, "validate_request", lambda *args: stub)
    monkeypatch.setattr(runner, "execute_run", lambda *args: pytest.fail("training must not run in dry-run"))
    rc = runner.main(["--config", "configs/academic_rare_class_clean.yaml", "--seed", "42",
                      "--output", "results/clean_revalidation/e1_rare_seed42", "--dry-run"])
    assert rc == 0
    assert not output.exists()
    payload = json.loads(capsys.readouterr().out)
    assert payload["training_started"] is False
    assert payload["status"] == "PREFLIGHT_VALIDATED_NOT_RUN"
    assert payload["metric_policy"]["primary_validation_selection"].startswith("fixed_9_class")


def test_seed_2026_dry_run_recommends_seed_specific_output(tmp_path):
    bundle = {
        "project_root": Path(tmp_path),
        "config_path": Path(tmp_path) / "configs/academic_rare_class_clean.yaml",
        "config_sha256": "x", "seed_dir": Path(tmp_path) / "results/clean_data_validation/rare_class/seed_2026",
        "artifact_sha256": {}, "sample_sha256": {}, "source_sha256": {},
        "class_supports": {"train": {}, "validation": {}, "test": {}},
        "overlaps": {"train-validation": 0, "train-test": 0, "validation-test": 0},
        "output_path": Path(tmp_path) / "results/clean_revalidation/e1_rare_seed2026",
        "seed": 2026,
        "protocol": "rare_class",
    }
    payload = runner.dry_run_summary(bundle)
    assert payload["seed"] == 2026
    assert "--seed 2026" in payload["recommended_execute_command"]
    assert "e1_rare_seed2026 --execute" in payload["recommended_execute_command"]


def test_execution_mode_is_required_and_mutually_exclusive():
    parser = runner.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--config", "x", "--seed", "42", "--output", "y"])
    with pytest.raises(SystemExit):
        parser.parse_args(["--config", "x", "--seed", "42", "--output", "y", "--dry-run", "--execute"])


def test_natural_validation_fixed_macro_f1_counts_absent_classes_as_zero():
    from src.metrics import evaluate_predictions

    y_true = np.asarray([0, 0, 1, 1, 2, 2])
    y_pred = y_true.copy()
    names = ["Benign", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web", "BruteForce", "Malware"]
    metrics = evaluate_predictions(
        y_true, y_pred, class_names=names, task="multiclass", print_report=False,
        macro_f1_labels=np.arange(9),
    )
    assert metrics.observed_class_macro_f1 == pytest.approx(1.0)
    assert metrics.macro_f1 == pytest.approx(3 / 9)
    assert metrics.per_class_support["Web"] == 0
    assert metrics.per_class_recall["Web"] is None
    assert metrics.per_class_f1["Web"] is None
    assert metrics.balanced_accuracy_class_scope == "Benign,DDoS,DoS"


def test_fixed_and_observed_macro_selection_rank_candidates_consistently():
    from sklearn.metrics import f1_score

    y_true = np.asarray([0, 1, 2, 3, 4, 5] * 10)
    predictions = [
        np.asarray([0, 1, 2, 3, 4, 5] * 10),
        np.asarray([0, 1, 2, 3, 4, 4] * 10),
        np.asarray([0, 1, 1, 3, 4, 5] * 10),
    ]
    observed = [f1_score(y_true, pred, average="macro", zero_division=0) for pred in predictions]
    fixed = [f1_score(y_true, pred, labels=np.arange(9), average="macro", zero_division=0)
             for pred in predictions]
    assert np.argsort(observed).tolist() == np.argsort(fixed).tolist()
    assert np.allclose(np.asarray(fixed), np.asarray(observed) * 6 / 9)

