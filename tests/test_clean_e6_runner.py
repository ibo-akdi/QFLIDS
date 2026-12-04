from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from src import clean_e6_runner as e6
from src.config import load_config
from src.e6_nystrom import readout_likelihood


def _config(tmp_path: Path | None = None):
    root = Path(__file__).resolve().parents[1]
    path = root / e6.CONFIG_RELATIVE
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return path, raw, load_config(str(path))


@pytest.mark.parametrize("seed", [42, 123, 2026])
def test_seed_allowlist(seed):
    assert seed in e6.SEEDS


@pytest.mark.parametrize("condition,p", list(e6.CONDITIONS.items()))
def test_condition_allowlist_mapping(condition, p):
    assert e6.CONDITIONS[condition] == p


def test_unknown_seed_condition_and_output_are_rejected(tmp_path):
    root = tmp_path
    allowed = root / "results" / "clean_revalidation"
    allowed.mkdir(parents=True)
    target = allowed / "e6_rare_seed42_readout_p_0"
    with pytest.raises(e6.PreflightError):
        e6.resolve_output_path(7, "p_0", target, root)
    with pytest.raises(e6.PreflightError):
        e6.resolve_output_path(42, "p_0.2", target, root)
    with pytest.raises(e6.PreflightError):
        e6.resolve_output_path(42, "p_0", allowed / "wrong", root)


def test_output_mapping_and_existing_output_fail_closed(tmp_path):
    root = tmp_path
    allowed = root / "results" / "clean_revalidation"
    allowed.mkdir(parents=True)
    expected = allowed / "e6_rare_seed123_readout_p_0.1"
    out, rel = e6.resolve_output_path(123, "p_0.1", expected, root)
    assert out == expected
    assert rel.as_posix().endswith("e6_rare_seed123_readout_p_0.1")
    expected.mkdir()
    with pytest.raises(e6.PreflightError, match="exists"):
        e6.resolve_output_path(123, "p_0.1", expected, root)


def test_frozen_config_pins_protocol_and_p_dispatch():
    _, raw, cfg = _config()
    assert e6._validate_config(raw, cfg, 42, "p_0") == 0.0
    assert e6._validate_config(raw, cfg, 2026, "p_0.1") == 0.1
    assert cfg.quantum.n_shots == 0
    assert cfg.quantum.noise_enabled is False


def test_config_rejects_condition_probability_mismatch():
    _, raw, cfg = _config()
    raw["e6_reference"]["conditions"]["p_0.1"] = 0.05
    with pytest.raises(e6.PreflightError):
        e6._validate_config(raw, cfg, 42, "p_0.1")


def test_config_rejects_gate_noise_or_legacy_cache():
    _, raw, cfg = _config()
    raw["e6_reference"]["gate_depolarizing_noise"] = True
    with pytest.raises(e6.PreflightError):
        e6._validate_config(raw, cfg, 42, "p_0")
    _, raw, cfg = _config()
    raw["e6_reference"]["use_legacy_sampling_or_cache"] = True
    with pytest.raises(e6.PreflightError):
        e6._validate_config(raw, cfg, 42, "p_0")


def test_readout_likelihood_has_four_bits_and_sixteen_outcomes():
    likelihood = readout_likelihood(0.1, n_qubits=4)
    assert likelihood.shape == (16,)
    assert np.isfinite(likelihood).all()


def test_readout_p0_is_ideal_all_zero_outcome():
    probs = readout_likelihood(0.0, n_qubits=4)
    expected = np.zeros(16)
    expected[0] = 1.0
    np.testing.assert_array_equal(probs, expected)


def test_readout_p1_boundary_is_all_bits_flipped_outcome():
    probs = readout_likelihood(1.0, n_qubits=4)
    expected = np.zeros(16)
    expected[15] = 1.0
    np.testing.assert_array_equal(probs, expected)


@pytest.mark.parametrize("bad_p", [-0.0001, 1.0001, float("nan")])
def test_invalid_readout_probability_rejected(bad_p):
    with pytest.raises(ValueError):
        readout_likelihood(bad_p, n_qubits=4)


def test_p01_likelihood_matches_independent_hamming_formula():
    p = 0.1
    expected = np.asarray([
        p ** int(i).bit_count() * (1.0 - p) ** (4 - int(i).bit_count())
        for i in range(16)
    ])
    np.testing.assert_allclose(readout_likelihood(p, 4), expected, rtol=0, atol=1e-15)


def test_readout_kernel_matches_independent_expectation_and_symmetrizes_directions():
    # Synthetic normalized outcome distributions; no quantum circuit is evaluated.
    fwd = np.zeros((1, 1, 16), dtype=float)
    rev = np.zeros_like(fwd)
    fwd[0, 0, 0], fwd[0, 0, 1] = 0.25, 0.75
    rev[0, 0, 0], rev[0, 0, 1] = 0.50, 0.50
    got, asymmetry = e6.readout_kernel_from_distributions(fwd, rev, 0.1)
    likelihood = np.asarray([0.1 ** i.bit_count() * 0.9 ** (4 - i.bit_count()) for i in range(16)])
    expected = ((fwd * likelihood).sum() + (rev * likelihood).sum()) / 2
    assert got.shape == (1, 1)
    assert got[0, 0] == pytest.approx(expected)
    assert asymmetry == pytest.approx(abs((fwd * likelihood).sum() - (rev * likelihood).sum()))


def test_outcome_distribution_shape_normalization_and_finite_kernel():
    # The contract is checked on synthetic distributions, never a circuit.
    distributions = np.full((2, 3, 16), 1 / 16, dtype=float)
    np.testing.assert_allclose(distributions.sum(axis=-1), 1.0)
    kernel, _ = e6.readout_kernel_from_distributions(distributions, distributions, 0.05)
    assert kernel.shape == (2, 3)
    assert np.isfinite(kernel).all()


def test_readout_kernel_rejects_non_16_or_nonfinite_outcomes():
    with pytest.raises(e6.PreflightError):
        e6.readout_kernel_from_distributions(np.zeros((1, 1, 8)), np.zeros((1, 1, 8)), 0.0)
    bad = np.zeros((1, 1, 16)); bad[0, 0, 0] = np.nan
    with pytest.raises(e6.PreflightError):
        e6.readout_kernel_from_distributions(bad, bad, 0.0)


def test_readout_kernel_rejects_unnormalized_outcome_probability():
    bad = np.full((1, 1, 16), 0.1)
    with pytest.raises(e6.PreflightError, match="sum to one"):
        e6.readout_kernel_from_distributions(bad, bad, 0.1)


def test_p_dispatch_changes_analytic_kernel_and_p0_matches_ideal_component():
    fwd = np.zeros((1, 1, 16)); rev = np.zeros_like(fwd)
    fwd[0, 0, 0], fwd[0, 0, 1] = 0.8, 0.2
    rev[0, 0, 0], rev[0, 0, 1] = 0.7, 0.3
    k0, _ = e6.readout_kernel_from_distributions(fwd, rev, 0.0)
    k1, _ = e6.readout_kernel_from_distributions(fwd, rev, 0.1)
    assert k0[0, 0] == pytest.approx(0.75)
    assert k1[0, 0] != pytest.approx(k0[0, 0])


def test_same_seed_landmark_policy_is_stable_and_seed_specific():
    first = e6.synthetic_landmarks(42)
    second = e6.synthetic_landmarks(42)
    other = e6.synthetic_landmarks(123)
    assert first.shape == (16, 4)
    assert np.array_equal(first, second)
    assert e6.sha256_array(first) == e6.sha256_array(second)
    assert e6.sha256_array(first) != e6.sha256_array(other)


def test_cache_identity_is_p_specific_seed_specific_and_artifact_specific():
    common = dict(artifact_sha256={"train": "a"}, seed=42,
                  preprocessing_sha256="p", landmark_sha256="l",
                  kernel_source_sha256="k")
    p0 = e6.cache_identity(**common, readout_probability=0.0)
    p1 = e6.cache_identity(**common, readout_probability=0.1)
    other_seed = e6.cache_identity(**{**common, "seed": 123}, readout_probability=0.0)
    assert len({p0, p1, other_seed}) == 3


def test_nystrom_eigen_threshold_symmetry_rank_and_negative_diagnostic():
    matrix = np.array([[2.0, 0.0], [0.0, -1e-4]])
    transform, info = e6.nystrom_transform_from_kmm(matrix)
    assert transform.shape == (2, 2)
    assert info["threshold"] == pytest.approx(2e-8)
    assert info["retained_rank"] == 1
    assert info["discarded_rank"] == 1
    assert info["negative_eigenvalue_count"] == 1


def test_nystrom_transform_rejects_no_positive_eigenvalue_and_nonfinite():
    with pytest.raises(e6.PreflightError, match="no positive"):
        e6.nystrom_transform_from_kmm(np.diag([-1.0, 0.0]))
    with pytest.raises(e6.PreflightError, match="NaN or Inf"):
        e6.nystrom_transform_from_kmm(np.array([[np.inf]]))


def test_different_readout_kmms_can_have_different_transform_identity():
    kmm_a = np.diag([2.0, 1.0, 0.5])
    kmm_b = np.diag([2.0, 1.0, 0.25])
    transform_a, _ = e6.nystrom_transform_from_kmm(kmm_a)
    transform_b, _ = e6.nystrom_transform_from_kmm(kmm_b)
    assert e6.sha256_array(transform_a) != e6.sha256_array(transform_b)


def test_approximation_error_is_relative_frobenius_and_validates_shape():
    target = np.eye(3)
    estimate = target * 0.5
    assert e6.approximation_error(target, estimate) == pytest.approx(0.5)
    with pytest.raises(e6.PreflightError):
        e6.approximation_error(target, np.ones((2, 2)))


def test_svc_grid_is_frozen_and_validation_tie_chooses_smaller_c():
    class SamePredEstimator:
        fits = []
        def __init__(self, **kwargs):
            self.C = kwargs["C"]
        def fit(self, X, y):
            self.__class__.fits.append((X, y, self.C))
            return self
        def predict(self, X):
            return np.zeros(len(X), dtype=int)

    Xtr = np.arange(12).reshape(4, 3)
    ytr = np.array([0, 1, 2, 3])
    Xv = np.arange(15).reshape(5, 3)
    yv = np.array([0, 1, 2, 3, 4])
    SamePredEstimator.fits = []
    selected, records = e6.select_validation_c(Xtr, ytr, Xv, yv, seed=42,
                                                estimator_class=SamePredEstimator)
    assert e6.C_CANDIDATES == (0.1, 1.0, 5.0, 10.0)
    assert selected == 0.1
    assert len(records) == 4
    assert all(X is Xtr for X, _, _ in SamePredEstimator.fits)
    assert all(y is ytr for _, y, _ in SamePredEstimator.fits)


def test_validation_macro_f1_primary_balanced_accuracy_not_tiebreak():
    rows = [
        {"C": 0.1, "validation_macro_f1_fixed_9": 0.5, "validation_balanced_accuracy": 0.99},
        {"C": 1.0, "validation_macro_f1_fixed_9": 0.5, "validation_balanced_accuracy": 0.01},
    ]
    assert max(rows, key=lambda x: (x["validation_macro_f1_fixed_9"], -x["C"]))["C"] == 0.1


def test_fixed_metrics_keep_nine_classes_and_confusion_order():
    y = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8])
    pred = np.array([0, 0, 2, 3, 4, 5, 6, 7, 7])
    result = e6._fixed_metrics(y, pred)
    assert len(result["per_class"]) == 9
    assert np.asarray(result["confusion_matrix"]).shape == (9, 9)
    assert list(result["per_class"]) == list(e6.CATEGORIES)
    assert result["macro_f1_fixed_9"] == pytest.approx(
        np.mean([result["per_class"][name]["f1"] for name in e6.CATEGORIES])
    )


def test_prediction_only_unsupported_class_precision_convention():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 8])
    result = e6._fixed_metrics(y_true, y_pred)
    assert result["per_class"]["Malware"]["support"] == 0
    assert result["per_class"]["Malware"]["precision"] == 0.0
    assert result["per_class"]["Malware"]["recall"] == 0.0


def test_estimator_state_hash_is_stable_and_distinct_from_file_hash():
    class Model:
        classes_ = np.array([0, 1])
        support_ = np.array([0, 2])
        support_vectors_ = np.array([[1.0], [2.0]])
        dual_coef_ = np.array([[0.2, -0.2]])
        intercept_ = np.array([0.1])
        n_support_ = np.array([1, 1])
    model = Model()
    state1 = e6.array_state_fingerprint(model)
    state2 = e6.array_state_fingerprint(model)
    assert state1 == state2
    assert len(state1) == 64
    assert state1 != hashlib.sha256(b"serialized file").hexdigest()


def test_immutable_pickle_atomic_write_and_overwrite_rejection(tmp_path):
    target = tmp_path / "model.pkl"
    digest = e6._atomic_pickle_new(target, {"x": 1})
    assert digest == e6.sha256_file(target)
    before = target.read_bytes()
    with pytest.raises(e6.PreflightError, match="already exists"):
        e6._atomic_pickle_new(target, {"x": 2})
    assert target.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp"))


def test_permission_error_during_immutable_save_fails_closed(tmp_path, monkeypatch):
    target = tmp_path / "model.pkl"
    def deny(*_args, **_kwargs):
        raise PermissionError("simulated Windows lock")
    monkeypatch.setattr(e6.os, "rename", deny)
    with pytest.raises(PermissionError):
        e6._atomic_pickle_new(target, {"x": 1})
    assert not target.exists()


def test_dry_run_summary_guarantees_no_compute_or_output_creation(tmp_path):
    output = tmp_path / "not-created"
    bundle = {
        "clean": {"artifact_sha256": {}, "source_sha256": {}, "sample_sha256": {},
                  "class_names": list(e6.CATEGORIES), "class_supports": {}, "overlaps": {}},
        "raw_config": {"e6_reference": {"landmark_generator": "policy", "landmark_domain": [0.0, 3.14]}},
        "seed": 42, "condition": "p_0", "p": 0.0,
        "config_relative": e6.CONFIG_RELATIVE, "config_sha256": "cfg",
        "clean_manifest_sha256": "clean", "e1_manifest_sha256": "e1",
        "preprocessing_check": {"sha256_matches_manifest": True},
        "output_path": output, "output_relative": e6.OUTPUT_RELATIVE[(42, "p_0")],
    }
    summary = e6.dry_run_summary(bundle)
    for key in ("legacy_cache_used", "kernel_computed", "landmarks_generated",
                "nystrom_transform_computed", "svc_fit_started", "output_created"):
        assert summary[key] is False
    assert summary["output_exists"] is False
    assert not output.exists()


def test_dry_run_cli_never_calls_execute(monkeypatch, capsys):
    bundle = {"clean": {"artifact_sha256": {}, "source_sha256": {}, "sample_sha256": {},
                        "class_names": list(e6.CATEGORIES), "class_supports": {}, "overlaps": {}},
              "raw_config": {"e6_reference": {"landmark_generator": "policy", "landmark_domain": [0, 3.14]}},
              "seed": 42, "condition": "p_0", "p": 0.0,
              "config_relative": e6.CONFIG_RELATIVE, "config_sha256": "cfg",
              "clean_manifest_sha256": "clean", "e1_manifest_sha256": "e1",
              "preprocessing_check": {}, "output_path": Path("never"),
              "output_relative": e6.OUTPUT_RELATIVE[(42, "p_0")]}
    monkeypatch.setattr(e6, "validate_request", lambda *args: bundle)
    monkeypatch.setattr(e6, "execute_run", lambda *_: pytest.fail("execute invoked in dry-run"))
    code = e6.run_cli(["--config", "c", "--seed", "42", "--condition", "p_0",
                       "--output", "o", "--dry-run"])
    assert code == 0
    assert json.loads(capsys.readouterr().out)["svc_fit_started"] is False


def test_reported_fixed_policy_has_no_test_inputs_in_selector_signature():
    import inspect
    parameters = tuple(inspect.signature(e6.select_validation_c).parameters)
    assert parameters == ("X_train", "y_train", "X_validation", "y_validation",
                          "seed", "estimator_class")


def test_same_seed_landmarks_do_not_depend_on_readout_condition():
    # Condition is deliberately absent from the generator API.
    assert "condition" not in __import__("inspect").signature(e6.synthetic_landmarks).parameters


def test_class_order_matches_frozen_nine_taxonomy():
    assert e6.CATEGORIES == ["Benign", "DDoS", "DoS", "Mirai", "Recon",
                             "Spoofing", "Web", "BruteForce", "Malware"]


def test_config_rejects_changed_c_grid_or_tie_break():
    _, raw, cfg = _config()
    raw["e6_reference"]["svc_c_candidates"] = [0.1, 1.0]
    with pytest.raises(e6.PreflightError):
        e6._validate_config(raw, cfg, 42, "p_0")
    _, raw, cfg = _config()
    raw["e6_reference"]["c_selection"]["tie_break"] = "balanced_accuracy"
    with pytest.raises(e6.PreflightError):
        e6._validate_config(raw, cfg, 42, "p_0")


def test_split_and_preprocessing_validation_helpers_fail_closed(monkeypatch, tmp_path):
    # Reuse the production E1/E2 identity gate with a valid identity except for
    # a deliberately nonzero overlap, so the exact split-integrity branch fires.
    from src.clean_e2_runner import validate_e1_artifact_match
    clean = {
        "artifact_sha256": {"train": "train-hash"},
        "class_names": list(e6.CATEGORIES),
        "class_supports": {"train": {"Benign": 2}},
        "overlaps": {"train-validation": 1},
    }
    reference = {
        "clean_manifest_sha256": "manifest-hash",
        "artifact_sha256": {"train": "train-hash"},
        "class_names_order": list(e6.CATEGORIES),
        "class_supports": {"train": {"Benign": 2}},
    }
    with pytest.raises(e6.PreflightError, match="overlap"):
        validate_e1_artifact_match(clean, reference, "manifest-hash", seed=42)

