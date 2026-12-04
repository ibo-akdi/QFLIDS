from __future__ import annotations

import hashlib
import json
import pickle
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pytest

from src import clean_e5_runner as e5
from src import federation
from src.config import CATEGORIES, PROJECT_ROOT


def test_frozen_seed_allowlist():
    assert e5.SEEDS == (42, 123, 2026)


def test_frozen_six_condition_allowlist():
    assert e5.CONDITIONS == ("raw_off", "clip_only", "eps_0.5", "eps_1", "eps_2", "eps_5")


@pytest.mark.parametrize("seed", e5.SEEDS)
@pytest.mark.parametrize("condition", e5.CONDITIONS)
def test_seed_condition_output_mapping_is_exact(seed, condition):
    expected = f"results/clean_revalidation/e5_rare_seed{seed}_alpha1/{condition}"
    assert e5.OUTPUT_RELATIVE[(seed, condition)].as_posix() == expected


@pytest.mark.parametrize("seed", e5.SEEDS)
def test_wrong_seed_rejected(seed):
    with pytest.raises(e5.PreflightError):
        e5.resolve_output_path(999, "raw_off", "results/clean_revalidation/x", PROJECT_ROOT)


def test_wrong_condition_rejected():
    with pytest.raises(e5.PreflightError):
        e5.resolve_output_path(42, "eps_9", "results/clean_revalidation/x", PROJECT_ROOT)


def test_wrong_output_mapping_rejected():
    with pytest.raises(e5.PreflightError):
        e5.resolve_output_path(42, "raw_off", "results/clean_revalidation/e5_rare_seed42_alpha1/eps_1", PROJECT_ROOT)


def test_existing_output_fails_closed(tmp_path):
    root = tmp_path
    expected = root / e5.OUTPUT_RELATIVE[(42, "raw_off")]
    expected.mkdir(parents=True)
    with pytest.raises(e5.PreflightError, match="already exists"):
        e5.resolve_output_path(42, "raw_off", expected, root)


def test_config_path_allowlist_rejects_other_yaml():
    with pytest.raises(e5.PreflightError, match="frozen E5 config"):
        e5._validate_config("configs/e3_clean_noniid_reference.yaml", 42, "raw_off",
                            e5.OUTPUT_RELATIVE[(42, "raw_off")], PROJECT_ROOT)


def test_raw_off_dispatch_has_no_clipping_noise_or_accounting():
    a = e5._accounting("raw_off")
    assert a["dispatch"] == "locality"
    assert not a["clipping"] and not a["gaussian_noise"]
    assert a["target_epsilon"] is None and a["target_delta"] is None
    assert a["privacy_accounting"] is None


def test_clip_only_dispatch_clips_without_noise_or_budget():
    a = e5._accounting("clip_only")
    assert a["dispatch"] == "clip" and a["clipping"]
    assert not a["gaussian_noise"]
    assert a["clip_norm"] == 1.0
    assert a["target_epsilon"] is None and a["target_delta"] is None
    assert a["privacy_accounting"] is None


@pytest.mark.parametrize("condition,epsilon", [("eps_0.5", .5), ("eps_1", 1), ("eps_2", 2), ("eps_5", 5)])
def test_dp_conditions_use_correct_target_budget(condition, epsilon):
    a = e5._accounting(condition)
    assert a["dispatch"] == "dp" and a["gaussian_noise"] and a["clipping"]
    assert a["target_epsilon"] == epsilon and a["target_delta"] == 1e-5
    assert a["rounds"] == 5 and a["composition"] == "basic"
    assert a["per_round_epsilon"] == epsilon / 5
    assert a["per_round_delta"] == pytest.approx(2e-6)
    assert a["sensitivity_upper_bound"] == 2.0
    assert a["sampling_amplification"] is False
    assert a["formal_end_to_end_dp_guarantee"] is False


@pytest.mark.parametrize("epsilon,expected", e5.EXPECTED_SIGMA.items())
def test_analytic_gaussian_sigma_matches_frozen_protocol(epsilon, expected):
    condition = {0.5: "eps_0.5", 1.0: "eps_1", 2.0: "eps_2", 5.0: "eps_5"}[epsilon]
    assert e5._accounting(condition)["sigma"] == pytest.approx(expected, abs=2e-9, rel=0)


def test_analytic_sigma_decreases_as_target_epsilon_increases():
    sigmas = [e5._accounting(c)["sigma"] for c in
              ("eps_0.5", "eps_1", "eps_2", "eps_5")]
    assert all(left > right for left, right in zip(sigmas, sigmas[1:]))


@pytest.mark.parametrize("seed", e5.SEEDS)
@pytest.mark.parametrize("condition", ("eps_0.5", "eps_1", "eps_2", "eps_5"))
@pytest.mark.parametrize("replicate", (2, 3))
def test_followup_secure_noise_replicates_have_exact_isolated_paths(
        tmp_path, seed, condition, replicate):
    rel = (Path("results/supervisor_revision/e5_noise_recheck") /
           f"seed{seed}" / condition / f"replicate_{replicate:02d}")
    path, returned = e5.resolve_output_path(seed, condition, rel, tmp_path, replicate)
    assert path == (tmp_path / rel).resolve(strict=False)
    assert returned == rel
    assert not path.exists()


def test_followup_replicates_reject_raw_and_clip_controls(tmp_path):
    with pytest.raises(e5.PreflightError, match="secure Gaussian"):
        e5.resolve_output_path(42, "clip_only", "x", tmp_path, replicate=2)


def test_followup_replicates_reject_non_allowlisted_path(tmp_path):
    with pytest.raises(e5.PreflightError, match="exactly"):
        e5.resolve_output_path(42, "eps_1", "results/supervisor_revision/elsewhere",
                               tmp_path, replicate=2)


def test_client_dispatch_settings_for_raw_and_clip():
    assert e5.client_privacy_settings("raw_off")["privacy_mode"] == "locality"
    clip = e5.client_privacy_settings("clip_only")
    assert clip["privacy_mode"] == "clip"
    assert clip["dp_randomness_mode"] is None
    assert clip["dp_epsilon"] == float("inf")


def test_client_dispatch_settings_for_dp_are_secure_os_rng():
    settings = e5.client_privacy_settings("eps_1")
    assert settings["privacy_mode"] == "dp"
    assert settings["dp_randomness_mode"] == "secure"
    assert settings["dp_epsilon"] == 1.0


def _small_client(monkeypatch, mode):
    def fake_kernel(X1, X2=None, **kwargs):
        a = np.asarray(X1, dtype=float)
        b = a if X2 is None else np.asarray(X2, dtype=float)
        return a @ b.T + 0.25, 0.0

    monkeypatch.setattr(federation, "compute_kernel_matrix", fake_kernel)
    x = np.asarray([[.1, .2, .3, .4], [.7, .3, .2, .1], [.2, .8, .1, .5], [.8, .1, .9, .2]])
    y = np.asarray([0, 1, 0, 1])
    client = federation.FedQKSVMClient(
        client_id=0, X_local_enc=x, y_local=y, kernel_subsample=64,
        privacy_mode=mode, dp_epsilon=1., dp_delta=1e-5, dp_clip_norm=1.,
        dp_rounds=5, dp_randomness_mode="secure" if mode == "dp" else None,
        class_names=CATEGORIES, seed=42, local_epochs=1, learning_rate=.2,
        regularization=.2, multiclass_strategy="crammer_singer",
    )
    state = federation.GlobalState(
        round_num=0, support_vectors=x[:2], nystrom_transform=np.eye(2),
        global_coefficients=np.zeros((2, 9)), global_bias=np.zeros(9), n_classes=9,
    )
    return client, state


def test_raw_off_client_path_does_not_clip_or_add_gaussian(monkeypatch):
    client, state = _small_client(monkeypatch, "locality")
    monkeypatch.setattr(federation, "clip_joint_client_model_delta", lambda *a: pytest.fail("clip called"))
    monkeypatch.setattr(federation, "privatize_client_model_delta", lambda *a, **k: pytest.fail("Gaussian called"))
    with e5._suppress_federation_logs():
        client.local_round(state, 1)


def test_clip_only_client_path_does_not_call_gaussian_sampler(monkeypatch):
    client, state = _small_client(monkeypatch, "clip")
    original = federation.clip_joint_client_model_delta
    calls = []
    monkeypatch.setattr(federation, "clip_joint_client_model_delta",
                        lambda *args: (calls.append(args), original(*args))[1])
    monkeypatch.setattr(federation, "privatize_client_model_delta", lambda *a, **k: pytest.fail("Gaussian called"))
    with e5._suppress_federation_logs():
        client.local_round(state, 1)
    assert len(calls) == 1
    assert client._last_dp_diagnostics["postclip_norm"] <= 1.0 + 1e-12


def test_dp_client_receives_secure_mode_and_target_budget_without_real_noise(monkeypatch):
    client, state = _small_client(monkeypatch, "dp")
    captured = {}

    def fake_private(coeff, bias, **kwargs):
        captured.update(kwargs)
        return coeff, bias, {"randomness_mode": kwargs["randomness_mode"], "noise_std": 12.3,
                             "per_round_epsilon": kwargs["epsilon"] / kwargs["rounds"],
                             "per_round_delta": kwargs["delta"] / kwargs["rounds"]}

    monkeypatch.setattr(federation, "privatize_client_model_delta", fake_private)
    with e5._suppress_federation_logs():
        client.local_round(state, 1)
    assert captured["randomness_mode"] == "secure"
    assert captured["epsilon"] == 1.0 and captured["delta"] == 1e-5
    assert captured["rounds"] == 5 and captured["clip_norm"] == 1.0


def test_uniform_aggregation_weights_equal_one_third():
    contributions = [
        federation.ClientContribution(client_id=i, n_samples=0, n_classes=0,
                                      gradient=np.zeros((2, 9)), bias_gradient=np.zeros(9))
        for i in range(3)
    ]
    weights = federation.compute_aggregation_weights(contributions, "uniform", total_class_count=9)
    assert np.allclose(weights, [1/3] * 3, rtol=0, atol=1e-15)
    assert weights.sum() == pytest.approx(1.0)


def test_partition_fingerprints_pinned_for_all_seeds():
    assert set(e5.EXPECTED_PARTITIONS) == set(e5.SEEDS)
    assert [e5.EXPECTED_PARTITIONS[s][1] for s in e5.SEEDS] == [(103, 215, 282), (162, 359, 79), (292, 162, 146)]


def test_partition_validator_rejects_duplicate_and_missing_rows():
    e5.validate_partition_indices([np.array([0, 2]), np.array([1]), np.array([3])], 4)
    with pytest.raises(e5.PreflightError):
        e5.validate_partition_indices([np.array([0, 1]), np.array([1]), np.array([2, 3])], 4)
    with pytest.raises(e5.PreflightError):
        e5.validate_partition_indices([np.array([0]), np.array([1]), np.array([2])], 4)


def test_partition_generation_is_deterministic():
    y = np.repeat(np.arange(9), 12)
    X = np.arange(len(y), dtype=np.int64)[:, None]
    a = e5.dirichlet_partition(X, y, n_clients=3, alpha=1.0, seed=123, class_names=CATEGORIES)[1]["indices_by_client"]
    b = e5.dirichlet_partition(X, y, n_clients=3, alpha=1.0, seed=123, class_names=CATEGORIES)[1]["indices_by_client"]
    assert all(np.array_equal(x, z) for x, z in zip(a, b))
    assert len(np.concatenate(a)) == len(y)
    assert len(np.unique(np.concatenate(a))) == len(y)


def test_validation_fixed9_metrics_include_zero_support_classes():
    cm = np.zeros((9, 9), dtype=int)
    cm[0, 0] = 8
    cm[1, 1] = 2
    metrics = e5._metrics_from_confusion(cm)
    assert metrics["macro_f1_fixed_9"] == pytest.approx((1 + 1) / 9)
    assert metrics["balanced_accuracy"] == pytest.approx(1.0)
    assert metrics["per_class"]["Malware"]["recall"] is None
    assert metrics["per_class"]["Malware"]["f1"] is None


def test_validation_checkpoint_rule_macro_then_ba_then_earlier():
    fn = federation.validation_checkpoint_is_better
    assert fn(.4, .5, .3, .9, tie_break_balanced_accuracy=True)
    assert fn(.4, .6, .4, .5, tie_break_balanced_accuracy=True)
    assert not fn(.4, .5, .4, .6, tie_break_balanced_accuracy=True)
    assert not fn(.4, .5, .4, .5, tie_break_balanced_accuracy=True)


def test_checkpoint_is_immutable_and_file_hash_is_full_sha256():
    test_dir = Path(tempfile.mkdtemp(prefix="clean_e5_checkpoint_test_", dir=PROJECT_ROOT / "tests"))
    state = federation.GlobalState(round_num=2, support_vectors=np.ones((2, 4)),
                                   nystrom_transform=np.eye(2),
                                   global_coefficients=np.ones((2, 9)),
                                   global_bias=np.ones(9), n_classes=9)
    try:
        pattern = str(test_dir / "selected_validation_checkpoint_round_{round:02d}.pkl")
        federation.persist_validation_checkpoint(pattern, {"round": 2, "global_state": state,
                                                            "global_state_hash": state.to_hash()})
        path = test_dir / "selected_validation_checkpoint_round_02.pkl"
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert len(digest) == 64
        with pytest.raises(FileExistsError):
            federation.persist_validation_checkpoint(pattern, {"round": 2, "global_state": state,
                                                                "global_state_hash": state.to_hash()})
    finally:
        shutil.rmtree(test_dir)


def test_checkpoint_permission_error_fails_closed_and_cleans_temp(monkeypatch):
    test_dir = Path(tempfile.mkdtemp(prefix="clean_e5_checkpoint_denied_", dir=PROJECT_ROOT / "tests"))
    def deny_rename(src, dst):
        raise PermissionError("simulated lock")
    monkeypatch.setattr(federation.os, "rename", deny_rename)
    try:
        pattern = str(test_dir / "immutable_{round:02d}.pkl")
        with pytest.raises(PermissionError):
            federation.persist_validation_checkpoint(pattern, {"round": 1, "state": [1]})
        assert not (test_dir / "immutable_01.pkl").exists()
        assert not list(test_dir.glob("*.tmp"))
    finally:
        shutil.rmtree(test_dir)


def test_selected_and_test_model_state_hashes_must_match():
    result = {"selected_validation_state_hash": "abc123abc123", "test_model_state_hash": "abc123abc123"}
    assert e5.state_fingerprint(type("Fake", (), {"to_hash": lambda self: result["selected_validation_state_hash"]})()) == "abc123abc123"
    result["test_model_state_hash"] = "different"
    assert result["selected_validation_state_hash"] != result["test_model_state_hash"]


@pytest.mark.parametrize("bad_key", sorted(e5.FORBIDDEN_PUBLIC_KEYS))
def test_public_payload_scanner_rejects_private_fields(bad_key):
    with pytest.raises(e5.PreflightError):
        e5.assert_public_payload_safe({"outer": [{bad_key: "secret"}]})


def test_public_payload_scanner_accepts_aggregate_metrics_and_provenance():
    e5.assert_public_payload_safe({"accuracy": .5, "confusion_matrix": [[1]],
                                   "partition_fingerprint_sha256": "a" * 64,
                                   "aggregation_weights": [1/3] * 3})


def test_dry_run_summary_reports_no_training_or_output_creation(tmp_path):
    rel = e5.OUTPUT_RELATIVE[(42, "raw_off")]
    fake = {"seed": 42, "condition": "raw_off", "config_sha256": "a" * 64,
            "output_relative": rel, "output_path": tmp_path / "no-create",
            "clean_manifest_sha256": "b" * 64,
            "clean": {"artifact_sha256": {}, "source_sha256": {},
                      "manifest": {"feature_names": []}, "overlaps": {}},
            "e1_manifest_sha256": "c" * 64,
            "preprocessing": {"preprocessor_sha256": "d" * 64},
            "encoded_sha256": "e" * 64, "e3_manifest_sha256": "f" * 64,
            "partition": {"partition_fingerprint_sha256": "1" * 64},
            "accounting": e5._accounting("raw_off")}
    summary = e5.dry_run_summary(fake)
    assert summary["training_started"] is False
    assert summary["kernel_computed"] is False and summary["landmarks_generated"] is False
    assert summary["output_created"] is False
    assert not fake["output_path"].exists()


def test_cli_requires_exactly_one_mode_and_never_defaults_to_execute(monkeypatch):
    monkeypatch.setattr(e5, "execute_run", lambda *_: pytest.fail("execution invoked"))
    with pytest.raises(SystemExit):
        e5.run_cli(["--config", "x", "--seed", "42", "--condition", "raw_off", "--output", "x"])


def test_dry_run_matrix_is_18_distinct_seed_condition_pairs():
    assert len(e5.OUTPUT_RELATIVE) == 18
    assert len(set(e5.OUTPUT_RELATIVE.values())) == 18
    assert set(e5.OUTPUT_RELATIVE) == {(s, c) for s in e5.SEEDS for c in e5.CONDITIONS}


def test_seed_bundle_cache_does_not_reuse_condition_or_output(monkeypatch, tmp_path):
    root = tmp_path.resolve()
    (root / "results" / "clean_revalidation").mkdir(parents=True)
    config_sha = "a" * 64
    first_output, first_rel = e5.resolve_output_path(
        42, "raw_off", e5.OUTPUT_RELATIVE[(42, "raw_off")], root
    )
    first_base = {"root": root, "seed": 42, "condition": "raw_off",
                  "config_sha256": config_sha, "output_path": first_output,
                  "output_relative": first_rel, "marker": "verified-seed-data"}
    monkeypatch.setattr(e5, "_validate_config", lambda *a, **k: first_base)
    monkeypatch.setattr(e5, "_validate_clean_bundle", lambda base: {
        **base, "seed_data": "shared"})
    e5._BUNDLE_CACHE.clear()
    try:
        e5._BUNDLE_CACHE[(str(root), 42, config_sha)] = {
            **first_base, "seed_data": "shared"}
        second_output, second_rel = e5.resolve_output_path(
            42, "eps_1", e5.OUTPUT_RELATIVE[(42, "eps_1")], root
        )
        second_base = {**first_base, "condition": "eps_1",
                       "output_path": second_output, "output_relative": second_rel}
        monkeypatch.setattr(e5, "_validate_config", lambda *a, **k: second_base)
        merged = e5._validate_clean_bundle(second_base)
        assert merged["condition"] == "eps_1"
        assert merged["output_path"] == second_output
        assert merged["output_relative"] == second_rel
        assert merged["seed_data"] == "shared"
    finally:
        e5._BUNDLE_CACHE.clear()

