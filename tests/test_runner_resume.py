from pathlib import Path

import run_experiments
from src.config import get_default_config


def test_full_suite_cache_signature_tracks_data_and_implementation(tmp_path, monkeypatch):
    train = tmp_path / "train.csv"
    validation = tmp_path / "validation.csv"
    test = tmp_path / "test.csv"
    train.write_text("train-a", encoding="utf-8")
    validation.write_text("validation", encoding="utf-8")
    test.write_text("test", encoding="utf-8")

    cfg = get_default_config("cache-test")
    cfg.data.train_csv = str(train)
    cfg.data.val_csv = str(validation)
    cfg.data.test_csv = str(test)

    monkeypatch.setattr(run_experiments, "_implementation_fingerprint", lambda: "source-v1")
    original = run_experiments._full_suite_cache_signature(cfg, 42, "non_iid")

    train.write_text("train-content-changed", encoding="utf-8")
    data_changed = run_experiments._full_suite_cache_signature(cfg, 42, "non_iid")
    monkeypatch.setattr(run_experiments, "_implementation_fingerprint", lambda: "source-v2")
    implementation_changed = run_experiments._full_suite_cache_signature(cfg, 42, "non_iid")

    assert len({original, data_changed, implementation_changed}) == 3


def test_full_suite_cache_reuse_requires_matching_signature_and_no_rerun_request(tmp_path):
    cached = tmp_path / "raw_results.csv"
    cached.write_text("metric\n1\n", encoding="utf-8")
    can_reuse = run_experiments._can_reuse_full_suite_result

    assert can_reuse(
        resume_completed=True, suite="privacy", rerun_suites=set(),
        marker_matches=True, cached_path=str(cached),
    )
    assert not can_reuse(
        resume_completed=True, suite="privacy", rerun_suites=set(),
        marker_matches=False, cached_path=str(cached),
    )
    assert not can_reuse(
        resume_completed=True, suite="privacy", rerun_suites={"privacy"},
        marker_matches=True, cached_path=str(cached),
    )
    assert not can_reuse(
        resume_completed=False, suite="privacy", rerun_suites=set(),
        marker_matches=True, cached_path=str(cached),
    )


def test_federated_runner_rejects_unimplemented_client_sampling():
    import pytest

    cfg = get_default_config("participation-test")
    run_experiments._validate_full_client_participation(cfg)

    cfg.federated.client_fraction = 0.5
    with pytest.raises(ValueError, match="all clients every round"):
        run_experiments._validate_full_client_participation(cfg)

    cfg.federated.client_fraction = 1.0
    cfg.federated.random_client_selection = True
    with pytest.raises(ValueError, match="all clients every round"):
        run_experiments._validate_full_client_participation(cfg)


def test_iid_row_indices_align_raw_and_encoded_client_views():
    import numpy as np
    from src.data_pipeline import iid_partition, iid_partition_indices

    labels = np.repeat(np.arange(3), 8)
    row_ids = np.arange(len(labels))
    raw = np.column_stack([row_ids, row_ids + 100])
    encoded = np.column_stack([row_ids * 0.01, row_ids * -0.01])
    indices = iid_partition_indices(labels, n_clients=4, seed=27)
    raw_clients, _ = iid_partition(raw, labels, n_clients=4, seed=27)
    encoded_clients, _ = iid_partition(encoded, labels, n_clients=4, seed=27)

    assert np.array_equal(np.sort(np.concatenate(indices)), row_ids)
    for idx, (raw_client, encoded_client) in enumerate(zip(raw_clients, encoded_clients)):
        expected = indices[idx]
        assert np.array_equal(raw_client[0], raw[expected])
        assert np.array_equal(encoded_client[0], encoded[expected])
        assert np.array_equal(raw_client[1], encoded_client[1])
        assert np.array_equal(raw_client[1], labels[expected])


def test_results_dir_option_routes_logs_to_isolated_root(tmp_path, monkeypatch):
    original_results = run_experiments.RESULTS_DIR
    original_logs = run_experiments.LOGS_DIR
    with monkeypatch.context() as patch:
        patch.setattr(run_experiments, "RESULTS_DIR", original_results)
        patch.setattr(run_experiments, "LOGS_DIR", original_logs)
        destination = tmp_path / "isolated-results"

        run_experiments._set_output_dirs(str(destination))

        assert run_experiments.RESULTS_DIR == destination.resolve()
        assert run_experiments.LOGS_DIR == destination.resolve() / "logs"


def test_failure_record_keeps_reason_without_result_rows(tmp_path):
    path = run_experiments.save_failure_record(
        "non_iid", "client empty after calibration", "ValueError: client empty",
        results_root=tmp_path,
    )
    import json

    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["status"] == "failed"
    assert "client empty" in record["error"]
    assert record["traceback"] == "ValueError: client empty"


def test_federated_seed_summary_writes_t_interval(tmp_path):
    import pandas as pd

    frames = [
        pd.DataFrame([{
            "seed": seed, "model_name": "Fed-QKSVM-Nystrom", "task": "multiclass",
            "n_clients": 3, "n_rounds": 5, "aggregation": "fed_class_noise",
            "macro_f1": score,
            "accuracy": [0.0, 0.0, 1.0][[42, 123, 2026].index(seed)],
            "per_class_recall_rare": [0.0, 0.0, 1.0][[42, 123, 2026].index(seed)],
        }])
        for seed, score in [(42, 0.2), (123, 0.4), (2026, 0.6)]
    ]
    run_experiments._write_seed_summary({"federated": frames}, str(tmp_path))

    summary = pd.read_csv(tmp_path / "federated" / "summary_results.csv")
    row = summary.loc[summary["metric"] == "macro_f1"].iloc[0]
    assert row["seed_count"] == 3
    assert abs(row["mean"] - 0.4) < 1e-12
    assert row["ci_low"] < row["mean"] < row["ci_high"]
    accuracy = summary.loc[summary["metric"] == "accuracy"].iloc[0]
    assert accuracy["ci_low"] == 0.0
    assert accuracy["ci_high"] == 1.0
    recall = summary.loc[summary["metric"] == "per_class_recall_rare"].iloc[0]
    assert recall["ci_low"] == 0.0
    assert recall["ci_high"] == 1.0


def test_environment_metadata_records_backend_and_optional_ram(tmp_path):
    import json

    run_experiments.save_environment_info(str(tmp_path))
    env = json.loads((tmp_path / "environment_info.json").read_text(encoding="utf-8"))
    assert env["quantum_backend"] == "PennyLane default.qubit/default.mixed"
    assert "ram_total_gib" in env
    assert "gpu_backend" in env
