from __future__ import annotations

import numpy as np
import pytest
import hashlib
import pickle

from src.clean_e3_runner import (
    AGGREGATIONS,
    ALPHAS,
    SEEDS,
    PreflightError,
    _output_relative,
    _partition_statistics,
    run_cli,
    validate_partition_indices,
)
from src.config import PROJECT_ROOT
from src.data_pipeline import dirichlet_partition
from src.federation import persist_validation_checkpoint


def _labels():
    # All nine classes have adequate support, with deliberately uneven priors.
    return np.repeat(np.arange(9), [70, 170, 100, 60, 60, 50, 35, 25, 30])


def test_e3_allowlists_and_alpha_specific_output_mapping():
    assert SEEDS == (42, 123, 2026)
    assert ALPHAS == (0.1, 0.5, 1.0, 10.0)
    assert _output_relative(123, 0.5).as_posix().endswith("e3_rare_seed123_alpha0.5")
    assert _output_relative(2026, 10.0).as_posix().endswith("e3_rare_seed2026_alpha10")
    assert _output_relative(2026, 0.1, attempt=2).as_posix().endswith(
        "e3_rare_seed2026_alpha0.1_attempt02"
    )
    with pytest.raises(PreflightError, match="allowlisted"):
        _output_relative(123, 0.1, attempt=2)
    assert AGGREGATIONS == ("fed_sample", "fed_class_noise")


def test_immutable_round_checkpoint_updates_use_unique_atomic_destinations(tmp_path):
    path_pattern = str(tmp_path / "selected_validation_checkpoint_round_{round:02d}.pkl")
    for round_number in (1, 3, 5):
        payload = {"round": round_number, "global_state_hash": f"state-{round_number}"}
        persist_validation_checkpoint(path_pattern, payload)
        target = tmp_path / f"selected_validation_checkpoint_round_{round_number:02d}.pkl"
        assert target.is_file()
        assert hashlib.sha256(target.read_bytes()).hexdigest()
        assert pickle.loads(target.read_bytes()) == payload
    assert sorted(p.name for p in tmp_path.glob("selected_validation_checkpoint_round_*.pkl")) == [
        "selected_validation_checkpoint_round_01.pkl",
        "selected_validation_checkpoint_round_03.pkl",
        "selected_validation_checkpoint_round_05.pkl",
    ]
    assert not list(tmp_path.glob("*.tmp"))


def test_immutable_checkpoint_refuses_existing_round_destination(tmp_path):
    path_pattern = str(tmp_path / "selected_round_{round:02d}.pkl")
    persist_validation_checkpoint(path_pattern, {"round": 2, "value": "first"})
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        persist_validation_checkpoint(path_pattern, {"round": 2, "value": "second"})
    assert pickle.loads((tmp_path / "selected_round_02.pkl").read_bytes())["value"] == "first"
    assert not list(tmp_path.glob("*.tmp"))


def test_immutable_checkpoint_rename_permission_error_fails_closed(tmp_path, monkeypatch):
    import src.federation as federation
    path_pattern = str(tmp_path / "selected_round_{round:02d}.pkl")

    def deny_rename(source, target):
        raise PermissionError("simulated access denied")

    monkeypatch.setattr(federation.os, "rename", deny_rename)
    with pytest.raises(PermissionError, match="simulated access denied"):
        persist_validation_checkpoint(path_pattern, {"round": 4, "value": "state"})
    assert not (tmp_path / "selected_round_04.pkl").exists()
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("alpha", ALPHAS)
def test_dirichlet_partition_is_deterministic_and_covers_rows_once(alpha):
    y = _labels()
    sentinel = np.arange(len(y), dtype=np.int64)[:, None]
    parts_a, info_a = dirichlet_partition(sentinel, y, 3, alpha, seed=123,
                                           class_names=[str(i) for i in range(9)])
    parts_b, info_b = dirichlet_partition(sentinel, y, 3, alpha, seed=123,
                                           class_names=[str(i) for i in range(9)])
    idx_a = [x[:, 0] for x, _ in parts_a]
    idx_b = [x[:, 0] for x, _ in parts_b]
    assert all(np.array_equal(a, b) for a, b in zip(idx_a, idx_b))
    assert info_a["forced_rebalance"] == info_b["forced_rebalance"]
    validate_partition_indices(idx_a, len(y), 3)
    assert all(np.array_equal(x[:, 0], idx) and np.array_equal(labels, y[idx])
               for (x, labels), idx in zip(parts_a, idx_a))


def test_partition_validator_rejects_duplicate_or_missing_rows():
    with pytest.raises(PreflightError, match="exactly once"):
        validate_partition_indices([np.array([0, 1]), np.array([1]), np.array([3])], 4, 3)


def test_partition_statistics_expose_missing_classes_and_jsd():
    y = _labels()
    # A valid but intentionally class-concentrated partition.
    ids = [np.arange(0, 170), np.arange(170, 370), np.arange(370, len(y))]
    stats = _partition_statistics(y, ids, alpha=0.1, seed=42,
                                  partition_info={"forced_rebalance": []})
    assert stats["all_train_rows_exactly_once"]
    assert len(stats["clients"]) == 3
    assert "sample_weighted_client_jsd_to_global_nats" in stats["heterogeneity"]
    assert stats["heterogeneity"]["missing_client_class_pairs"] >= 0
    assert all("class_supports" in client and "missing_classes" in client
               for client in stats["clients"])


def test_empty_client_is_rejected_after_partition_policy():
    with pytest.raises(PreflightError, match="Empty client"):
        validate_partition_indices([np.array([0, 1, 2]), np.array([], dtype=int),
                                    np.array([3, 4, 5])], 6, 3)


@pytest.mark.parametrize("seed,alpha,message", [
    (7, 0.1, "Seed must"), (42, 0.3, "Alpha must"),
])
def test_unallowlisted_seed_or_alpha_fails_closed(seed, alpha, message):
    from src.clean_e3_runner import validate_request
    with pytest.raises(PreflightError, match=message):
        validate_request("configs/e3_clean_noniid_reference.yaml", seed, alpha,
                         "results/clean_revalidation/invalid")


def test_wrong_config_and_output_pairings_are_rejected():
    from src.clean_e3_runner import validate_request
    with pytest.raises(PreflightError, match="Only the pinned E3 clean config"):
        validate_request("configs/non_iid.yaml", 42, 0.1,
                         "results/clean_revalidation/e3_rare_seed42_alpha0.1")
    with pytest.raises(PreflightError, match="Output must be exactly"):
        validate_request("configs/e3_clean_noniid_reference.yaml", 42, 0.1,
                         "results/clean_revalidation/wrong")


def test_attempt02_dry_run_and_existing_output_rejection_are_isolated(tmp_path, monkeypatch, capsys):
    """Exercise both output states without assuming the real E3 run is absent."""
    import json
    from pathlib import Path
    import src.clean_e3_runner as runner

    # Build a temporary project root with the pinned config and only the
    # read-only metadata needed by _load_request. Keep the production output
    # path checks and dry-run/execute dispatch real.
    root = tmp_path / "isolated-project"
    (root / "configs").mkdir(parents=True)
    (root / "results" / "clean_revalidation").mkdir(parents=True)
    (root / runner.CONFIG_RELATIVE).write_bytes(
        (PROJECT_ROOT / runner.CONFIG_RELATIVE).read_bytes()
    )
    e1_dir = root / "results" / "clean_revalidation" / "e1_rare_seed2026"
    e1_dir.mkdir(parents=True)
    e1_path = e1_dir / "run_manifest.json"
    e1_path.write_text(json.dumps({"seed": 2026, "status": "COMPLETED"}), encoding="utf-8")
    clean_manifest = root / "clean_manifest.json"
    clean_manifest.write_text("{}", encoding="utf-8")
    labels = _labels()
    clean = {
        "manifest_path": clean_manifest,
        "artifact_sha256": {"train": "a" * 64},
        "source_sha256": {"train": "b" * 64},
        "class_supports": {"train": {name: int((labels == i).sum())
                                          for i, name in enumerate(
                                              runner.CATEGORIES)}},
        "overlaps": {"train-validation": 0, "train-test": 0,
                     "validation-test": 0},
        "encoded_labels": {"train": labels},
    }
    monkeypatch.setattr(runner, "validate_clean_artifacts", lambda *a, **k: clean)
    monkeypatch.setattr(runner, "validate_e1_artifact_match", lambda *a, **k: None)
    monkeypatch.setattr(runner, "validate_e1_preprocessing_config", lambda *a, **k: None)
    monkeypatch.setattr(runner, "validate_e1_preprocessing_artifacts",
                        lambda *a, **k: {"preprocessor_sha256": "c" * 64})
    runner._SEED_DATA_CACHE.clear()
    original_validate = runner.validate_request
    monkeypatch.setattr(
        runner, "validate_request",
        lambda config, seed, alpha, output: original_validate(
            config, seed, alpha, output, root
        ),
    )
    monkeypatch.setattr(runner, "execute_run",
                        lambda *_: pytest.fail("model execution must not start in this test"))

    relative_output = _output_relative(2026, 0.1, attempt=2)
    isolated_output = root / relative_output

    # Scenario A: allowlisted output is absent. Genuine production preflight
    # runs against isolated metadata and must not create output or parent paths.
    assert not isolated_output.exists()
    assert runner.run_cli([
        "--config", runner.CONFIG_RELATIVE.as_posix(), "--seed", "2026",
        "--alpha", "0.1", "--output", relative_output.as_posix(), "--dry-run",
    ]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["training_started"] is False
    assert summary["kernel_or_landmarks_computed"] is False
    assert summary["output_exists"] is False
    assert not isolated_output.exists()
    assert (root / "results" / "clean_revalidation").is_dir()

    # Scenario B: an existing allowed output is rejected before execute_run;
    # a sentinel proves that neither overwrite nor resume occurred.
    isolated_output.mkdir()
    sentinel = isolated_output / "run_manifest.json"
    sentinel.write_text('{"status":"COMPLETED","fixture":true}', encoding="utf-8")
    original_bytes = sentinel.read_bytes()
    assert runner.run_cli([
        "--config", runner.CONFIG_RELATIVE.as_posix(), "--seed", "2026",
        "--alpha", "0.1", "--output", relative_output.as_posix(), "--execute",
    ]) == 2
    assert sentinel.read_bytes() == original_bytes
    assert "PreflightError" in capsys.readouterr().err

    # The actual completed experiment is also checked read-only: its existence
    # must trigger the same fail-closed path and its key records stay unchanged.
    real_output = PROJECT_ROOT / relative_output
    before = {
        name: hashlib.sha256((real_output / name).read_bytes()).hexdigest()
        for name in ("run_manifest.json", "results.json")
    }
    with pytest.raises(runner.PreflightError, match="Output already exists"):
        original_validate(runner.CONFIG_RELATIVE, 2026, 0.1, relative_output)
    after = {
        name: hashlib.sha256((real_output / name).read_bytes()).hexdigest()
        for name in ("run_manifest.json", "results.json")
    }
    assert after == before
    runner._SEED_DATA_CACHE.clear()


def test_iid_fallback_is_rejected_from_config(tmp_path):
    import yaml
    from src.clean_e3_runner import CONFIG_RELATIVE, _load_request

    config_path = tmp_path / CONFIG_RELATIVE
    config_path.parent.mkdir(parents=True)
    raw = yaml.safe_load((PROJECT_ROOT / CONFIG_RELATIVE).read_text(encoding="utf-8"))
    raw["federated"]["partition_type"] = "iid"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    output_rel = _output_relative(42, 0.1)
    (tmp_path / "results" / "clean_revalidation").mkdir(parents=True)
    with pytest.raises(PreflightError, match="partition_type"):
        _load_request(config_path, 42, 0.1, tmp_path / output_rel, tmp_path)


def test_dry_run_cli_never_calls_execute(monkeypatch, capsys):
    import src.clean_e3_runner as runner

    monkeypatch.setattr(runner, "validate_request", lambda *args, **kwargs: {
        "seed": 42, "alpha": 0.1, "config_relative": runner.CONFIG_RELATIVE,
        "config_sha256": "a" * 64, "clean_manifest_sha256": "b" * 64,
        "e1_manifest_sha256": "c" * 64, "clean": {"artifact_sha256": {},
        "source_sha256": {}, "class_supports": {}, "overlaps": {}},
        "preprocessing_check": {}, "partition": {}, "config": type("C", (), {
            "federated": type("F", (), {"n_clients": 3, "n_rounds": 5,
            "local_epochs": 3, "learning_rate": .2, "regularization": .2,
            "optimizer": "sgd", "n_nystrom_landmarks": 16,
            "kernel_subsample": 64, "landmark_source": "synthetic"})()
        })(), "output_path": __import__("pathlib").Path("unused"),
        "output_relative": __import__("pathlib").Path("results/clean_revalidation/unused"),
    })
    monkeypatch.setattr(runner, "execute_run", lambda bundle: pytest.fail("execution reached from dry-run"))
    result = run_cli(["--config", "configs/e3_clean_noniid_reference.yaml", "--seed", "42",
                      "--alpha", "0.1", "--output", "results/clean_revalidation/unused", "--dry-run"])
    assert result == 0
    assert '"training_started": false' in capsys.readouterr().out

