from __future__ import annotations

import json
import shutil
import tempfile
import uuid
from pathlib import Path

import numpy as np
import pytest
import yaml

from src import clean_e2_runner as runner
from src.federation import persist_validation_checkpoint, validation_checkpoint_is_better


def _project(tmp_path: Path) -> tuple[Path, Path, Path]:
    root = tmp_path / "project"
    config_dir = root / "configs"
    allowed_output_root = root / "results" / "clean_revalidation"
    config_dir.mkdir(parents=True)
    allowed_output_root.mkdir(parents=True)
    source_config = Path(__file__).parents[1] / runner.CONFIGS_BY_SEED[123]
    config_path = config_dir / runner.CONFIGS_BY_SEED[123].name
    shutil.copyfile(source_config, config_path)
    return root, config_path, root / runner.OUTPUTS_BY_SEED[123]


def test_pinned_clean_e2_config_is_accepted(tmp_path):
    root, config_path, output = _project(tmp_path)
    bundle = runner._load_and_validate_config(config_path, 123, output, root)
    assert bundle["config"].federated.n_nystrom_landmarks == 16
    assert bundle["config"].federated.kernel_subsample == 64
    assert tuple(bundle["raw_config"]["e2_reference"]["aggregation_methods"]) == runner.AGGREGATIONS


def test_wrong_config_is_rejected(tmp_path):
    root, _, output = _project(tmp_path)
    other = root / "configs" / "academic_rare_class_clean.yaml"
    other.write_text("name: wrong\n", encoding="utf-8")
    with pytest.raises(runner.PreflightError, match="pinned E2 clean config"):
        runner._load_and_validate_config(other, 42, output, root)


def test_wrong_seed_is_rejected(tmp_path):
    root, config_path, output = _project(tmp_path)
    with pytest.raises(runner.PreflightError, match="pinned E2 clean config"):
        runner._load_and_validate_config(config_path, 2026, output, root)


def test_existing_output_is_rejected(tmp_path):
    root, config_path, output = _project(tmp_path)
    output.mkdir(parents=True)
    with pytest.raises(runner.PreflightError, match="already exists"):
        runner._load_and_validate_config(config_path, 123, output, root)


def test_wrong_output_path_is_rejected(tmp_path):
    root, config_path, _ = _project(tmp_path)
    with pytest.raises(runner.PreflightError, match="exactly"):
        runner._load_and_validate_config(config_path, 123, root / "results" / "old_e2", root)


def test_output_path_outside_clean_allowlist_is_rejected(tmp_path):
    root, config_path, _ = _project(tmp_path)
    wrong = root / "results" / "clean_revalidation" / "other"
    with pytest.raises(runner.PreflightError, match="exactly"):
        runner._load_and_validate_config(config_path, 123, wrong, root)


def test_seed42_checkpoint_revalidation_requires_explicit_flag(tmp_path):
    root = tmp_path / "project"
    (root / "configs").mkdir(parents=True)
    (root / "results" / "clean_revalidation").mkdir(parents=True)
    config_path = root / runner.CONFIGS_BY_SEED[42]
    shutil.copyfile(Path(__file__).parents[1] / runner.CONFIGS_BY_SEED[42], config_path)
    output = root / "results" / "supervisor_revision" / "e2_seed42_revalidation"
    with pytest.raises(runner.PreflightError, match="exactly"):
        runner._load_and_validate_config(config_path, 42, output, root)
    bundle = runner._load_and_validate_config(config_path, 42, output, root,
                                              supervisor_revalidation=True)
    assert bundle["supervisor_revalidation"] is True
    assert bundle["output_relative"].as_posix() == "results/supervisor_revision/e2_seed42_revalidation"


def test_seed42_checkpoint_revalidation_rejects_wrong_output(tmp_path):
    root = tmp_path / "project"
    (root / "configs").mkdir(parents=True)
    (root / "results" / "clean_revalidation").mkdir(parents=True)
    config_path = root / runner.CONFIGS_BY_SEED[42]
    shutil.copyfile(Path(__file__).parents[1] / runner.CONFIGS_BY_SEED[42], config_path)
    wrong = root / "results" / "supervisor_revision" / "other"
    with pytest.raises(runner.PreflightError, match="exactly"):
        runner._load_and_validate_config(config_path, 42, wrong, root,
                                         supervisor_revalidation=True)


def test_failed_first_attempt_output_is_not_allowlisted_for_new_config(tmp_path):
    root, config_path, _ = _project(tmp_path)
    failed_output = root / "results" / "clean_revalidation" / "e2_rare_seed123"
    with pytest.raises(runner.PreflightError, match="exactly"):
        runner._load_and_validate_config(config_path, 123, failed_output, root)


def test_methodology_drift_in_config_is_rejected(tmp_path):
    root, config_path, output = _project(tmp_path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw["federated"]["n_nystrom_landmarks"] = 8
    config_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    with pytest.raises(runner.PreflightError, match="n_nystrom_landmarks"):
        runner._load_and_validate_config(config_path, 123, output, root)


def test_legacy_csv_fallback_is_rejected(tmp_path):
    root, config_path, output = _project(tmp_path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw["data"]["train_csv"] = "legacy/train.csv"
    config_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    with pytest.raises(runner.PreflightError, match="legacy CSV"):
        runner._load_and_validate_config(config_path, 123, output, root)


def test_wrong_aggregation_arm_is_rejected(tmp_path):
    root, config_path, output = _project(tmp_path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw["e2_reference"]["aggregation_methods"] = ["fed_sample"]
    config_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    with pytest.raises(runner.PreflightError, match="aggregation methods"):
        runner._load_and_validate_config(config_path, 123, output, root)


def test_clean_artifact_manifest_mismatch_is_rejected():
    clean = {
        "artifact_sha256": {"train": "a", "validation": "b", "test": "c"},
        "class_names": ["Benign", "DDoS"],
        "class_supports": {"train": {"Benign": 1}},
        "overlaps": {"train-validation": 0},
    }
    reference = {
        "artifact_sha256": {"train": "x", "validation": "b", "test": "c"},
        "class_names_order": ["Benign", "DDoS"],
        "class_supports": {"train": {"Benign": 1}},
        "clean_manifest_sha256": "manifest",
    }
    with pytest.raises(runner.PreflightError, match="NPZ artifact hashes"):
        runner.validate_e1_artifact_match(clean, reference, "manifest")


def test_partition_is_deterministic_complete_and_disjoint():
    y = np.repeat(np.arange(9), 10)
    first = runner._validate_partition(y, seed=42)
    second = runner._validate_partition(y, seed=42)
    assert first["clients"] == second["clients"]
    assert sorted(np.concatenate(first["indices"]).tolist()) == list(range(len(y)))
    assert all(len(np.unique(idx)) == len(idx) for idx in first["indices"])
    # np.array_split is applied class-by-class; remainders accumulate by client.
    assert [item["n_samples"] for item in first["clients"]] == [36, 27, 27]


def test_invalid_partition_assignment_is_rejected(monkeypatch):
    monkeypatch.setattr(runner, "iid_partition_indices", lambda *a, **k: [
        np.array([0, 1]), np.array([1]), np.array([2]),
    ])
    with pytest.raises(runner.PreflightError, match="exactly once"):
        runner._validate_partition(np.array([0, 1, 2]))


def test_aggregation_arms_must_share_partition_landmark_transform_and_init():
    shared = {
        name: {"partition_hashes": ["p0", "p1"], "landmark_sha256": "lm",
               "nystrom_transform_sha256": "nt", "initial_state_hash": "init"}
        for name in runner.AGGREGATIONS
    }
    runner.validate_shared_method_provenance(shared)
    shared["fed_class_noise"]["landmark_sha256"] = "other"
    with pytest.raises(runner.PreflightError, match="landmark_sha256"):
        runner.validate_shared_method_provenance(shared)


def test_validation_checkpoint_selection_uses_macro_f1_then_ba_only():
    assert validation_checkpoint_is_better(0.4, 0.2, 0.3, 0.9,
                                           tie_break_balanced_accuracy=True)
    assert validation_checkpoint_is_better(0.4, 0.3, 0.4, 0.2,
                                           tie_break_balanced_accuracy=True)
    assert not validation_checkpoint_is_better(0.4, 0.1, 0.4, 0.2,
                                               tie_break_balanced_accuracy=True)
    assert not validation_checkpoint_is_better(0.4, 0.9, 0.4, 0.2,
                                               tie_break_balanced_accuracy=False)


def test_dry_run_never_calls_execution_or_creates_output(tmp_path, monkeypatch, capsys):
    out = tmp_path / "must-not-exist"
    bundle = {"output_path": out}
    monkeypatch.setattr(runner, "validate_request", lambda *a: bundle)
    monkeypatch.setattr(runner, "dry_run_summary", lambda _: {"training_started": False})
    monkeypatch.setattr(runner, "execute_run", lambda *_: pytest.fail("execute called in dry-run"))
    assert runner.run_cli(["--config", "dummy", "--seed", "123", "--output", str(out), "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["training_started"] is False
    assert not out.exists()


def test_cli_requires_explicit_dry_run_or_execute(monkeypatch):
    monkeypatch.setattr(runner, "validate_request", lambda *a: pytest.fail("validation should not run"))
    with pytest.raises(SystemExit):
        runner.run_cli(["--config", "dummy", "--seed", "42", "--output", "dummy"])


def test_execute_flag_is_explicit_and_routes_only_to_clean_e2(monkeypatch):
    bundle = {"output_path": Path("unused")}
    calls = []
    monkeypatch.setattr(runner, "validate_request", lambda *a: bundle)
    monkeypatch.setattr(runner, "execute_run", lambda item: calls.append(item))
    assert runner.run_cli(["--config", "dummy", "--seed", "123", "--output", "dummy", "--execute"]) == 0
    assert calls == [bundle]


def test_no_legacy_checkpoint_or_cache_is_permitted_in_clean_config(tmp_path):
    root, config_path, output = _project(tmp_path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw["e2_reference"]["use_legacy_sampling_or_cache"] = True
    config_path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    with pytest.raises(runner.PreflightError, match="Legacy sampling/cache"):
        runner._load_and_validate_config(config_path, 123, output, root)



def test_seed42_is_read_only_and_seed2026_config_is_allowlisted(tmp_path):
    root = tmp_path / "project"
    (root / "configs").mkdir(parents=True)
    (root / "results/clean_revalidation").mkdir(parents=True)
    for seed in (42, 123, 2026):
        relative = runner.CONFIGS_BY_SEED[seed]
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(__file__).parents[1] / relative, target)
    output = root / runner.OUTPUTS_BY_SEED[2026]
    with pytest.raises(runner.PreflightError, match="read-only completed reference"):
        runner._load_and_validate_config(root / runner.CONFIGS_BY_SEED[42], 42,
                                         root / runner.OUTPUTS_BY_SEED[42], root)
    accepted = runner._load_and_validate_config(
        root / runner.CONFIGS_BY_SEED[2026], 2026, output, root
    )
    assert accepted["seed"] == 2026
    assert accepted["output_relative"] == runner.OUTPUTS_BY_SEED[2026]


def test_seeded_partition_differs_between_requested_seeds_and_is_repeatable():
    y = np.repeat(np.arange(9), 30)
    p123a = runner._validate_partition(y, seed=123)
    p123b = runner._validate_partition(y, seed=123)
    p2026 = runner._validate_partition(y, seed=2026)
    assert p123a["clients"] == p123b["clients"]
    assert [x["partition_sha256"] for x in p123a["clients"]] != [
        x["partition_sha256"] for x in p2026["clients"]
    ]


def test_checkpoint_file_validation_binds_round_state_data_and_context():
    test_root = Path(__file__).parents[1] / "results" / "clean_revalidation"
    temp_root = Path(tempfile.mkdtemp(prefix=f".checkpoint_test_{uuid.uuid4().hex}_", dir=test_root))
    path = temp_root / "selected.pkl"
    payload = {"round": 5, "global_state_hash": "state", "context": {"config": "hash"},
               "dataset_fingerprint_sha256": "data", "config": {"seed": 123}}
    try:
        persist_validation_checkpoint(str(path), payload)
        assert path.is_file() and not path.with_suffix(".pkl.tmp").exists()
        digest, loaded = runner.validate_selected_checkpoint(
            path, expected_round=5, expected_state_hash="state",
            expected_context={"config": "hash"}, expected_dataset_fingerprint="data"
        )
        assert len(digest) == 64 and loaded["config"]["seed"] == 123
        with pytest.raises(runner.PreflightError, match="round"):
            runner.validate_selected_checkpoint(path, expected_round=4, expected_state_hash="state",
                                                expected_context={"config": "hash"},
                                                expected_dataset_fingerprint="data")
        with pytest.raises(runner.PreflightError, match="data fingerprint"):
            runner.validate_selected_checkpoint(path, expected_round=5, expected_state_hash="state",
                                                expected_context={"config": "hash"},
                                                expected_dataset_fingerprint="other")
        with pytest.raises(runner.PreflightError, match="context"):
            runner.validate_selected_checkpoint(path, expected_round=5, expected_state_hash="state",
                                                expected_context={"config": "other"},
                                                expected_dataset_fingerprint="data")
        with pytest.raises(runner.PreflightError, match="state hash"):
            runner.validate_selected_checkpoint(path, expected_round=5, expected_state_hash="other",
                                                expected_context={"config": "hash"},
                                                expected_dataset_fingerprint="data")
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


def test_checkpoint_dataset_fingerprint_comes_from_federation_manifest_schema():
    # The actual federation result carries metrics and selected-state hashes;
    # its sibling experiment manifest carries dataset_fingerprint_sha256.
    actual_result_schema = {
        "aggregation": "fed_sample", "best_validation_round": 5,
        "selected_validation_state_hash": "state", "test_model_state_hash": "state",
        "test_metrics": {"macro_f1": 0.15},
    }
    actual_manifest_schema = {"dataset_fingerprint_sha256": "a" * 64}
    assert runner.resolve_checkpoint_dataset_fingerprint(
        actual_result_schema, actual_manifest_schema
    ) == "a" * 64

    # If result schema later duplicates the fingerprint, disagreement fails closed.
    with pytest.raises(runner.PreflightError, match="fingerprints differ"):
        runner.resolve_checkpoint_dataset_fingerprint(
            {**actual_result_schema, "dataset_fingerprint_sha256": "b" * 64},
            actual_manifest_schema,
        )
    for invalid in (None, "", "not-a-sha256", "g" * 64):
        with pytest.raises(runner.PreflightError, match="valid dataset_fingerprint"):
            runner.resolve_checkpoint_dataset_fingerprint(
                actual_result_schema, {"dataset_fingerprint_sha256": invalid}
            )


def test_checkpoint_landmark_transform_and_selected_test_state_are_bound():
    manifest = {"landmark_sha256": "landmark", "nystrom_transform_sha256": "transform"}
    payload = dict(manifest)
    runner.validate_checkpoint_kernel_provenance(payload, manifest)
    with pytest.raises(runner.PreflightError, match="landmark hash"):
        runner.validate_checkpoint_kernel_provenance(
            {**payload, "landmark_sha256": "other"}, manifest
        )
    with pytest.raises(runner.PreflightError, match="Nyström transform hash"):
        runner.validate_checkpoint_kernel_provenance(
            {**payload, "nystrom_transform_sha256": "other"}, manifest
        )

    runner.validate_selected_state_matches_test({
        "selected_validation_state_hash": "state", "test_model_state_hash": "state"
    })
    for result in (
        {"selected_validation_state_hash": "state", "test_model_state_hash": "other"},
    ):
        with pytest.raises(runner.PreflightError, match="Test used a state"):
            runner.validate_selected_state_matches_test(result)
    for result in (
        {"selected_validation_state_hash": "state"},
        {"selected_validation_state_hash": "state", "selected_state_matches_final_test_state": True},
        {"selected_validation_state_hash": "state", "test_model_state_hash": ""},
    ):
        with pytest.raises(runner.PreflightError, match="hashes are required"):
            runner.validate_selected_state_matches_test(result)


def test_final_test_state_provenance_persists_both_actual_hashes():
    result = {
        "selected_validation_state_hash": "a" * 12,
        "test_model_state_hash": "a" * 12,
    }
    assert runner.resolve_final_test_state_provenance(result) == {
        "selected_model_state_hash": "a" * 12,
        "final_test_model_state_hash": "a" * 12,
        "selected_state_matches_final_test_state": True,
    }

    with pytest.raises(runner.PreflightError, match="other than"):
        runner.resolve_final_test_state_provenance({
            "selected_validation_state_hash": "a" * 12,
            "test_model_state_hash": "b" * 12,
        })
    with pytest.raises(runner.PreflightError, match="hashes are required"):
        runner.resolve_final_test_state_provenance({
            "selected_validation_state_hash": "a" * 12,
            "test_model_state_hash": None,
        })

