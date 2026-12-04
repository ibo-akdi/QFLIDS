"""Regression coverage for the exact E1 preprocessing identity requirement."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from src import clean_e2_runner as runner
from src.data_pipeline import GlobalPreprocessor

ROOT = Path(__file__).parents[1]


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "project"
    (root / "configs").mkdir(parents=True)
    (root / "results/clean_revalidation").mkdir(parents=True)
    for path in (runner.CONFIG_RELATIVE, runner.LEGACY_CONFIG_RELATIVE,
                 runner.CONFIGS_BY_SEED[123]):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        (root / path).write_bytes((ROOT / path).read_bytes())
    return root, root / runner.CONFIGS_BY_SEED[123], root / runner.OUTPUTS_BY_SEED[123]


def test_v2_config_changes_only_the_verified_angle_bound():
    old = yaml.safe_load((ROOT / runner.LEGACY_CONFIG_RELATIVE).read_text(encoding="utf-8"))
    new = yaml.safe_load((ROOT / runner.CONFIG_RELATIVE).read_text(encoding="utf-8"))
    assert old["data"]["angle_range_max"] == np.pi
    assert new["data"]["angle_range_max"] == runner.E1_ANGLE_MAX
    old["data"]["angle_range_max"] = new["data"]["angle_range_max"]
    assert old == new


@pytest.mark.parametrize("key,value", [
    ("angle_range_max", float(np.pi)), ("angle_range_min", 1e-16),
    ("pca_random_state", 123), ("preprocessing_mode", "federated_statistics"),
])
def test_nearby_or_changed_preprocessing_is_rejected(project, key, value):
    root, config, output = project
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    raw["data"][key] = value
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(runner.PreflightError, match="angle range|pca_random_state|preprocessing_mode"):
        runner._load_and_validate_config(config, 123, output, root)


def test_e1_snapshot_mismatch_rejected_before_fit(project):
    root, config, output = project
    cfg = runner._load_and_validate_config(config, 123, output, root)["config"]
    data = {k: getattr(cfg.data, k) for k in (
        "n_pca_components", "pca_random_state", "angle_range_min", "angle_range_max")}
    reference = {"config_snapshot": {"data": data}}
    runner.validate_e1_preprocessing_config(cfg, reference)
    reference["config_snapshot"]["data"]["angle_range_max"] = np.pi
    with pytest.raises(runner.PreflightError, match="angle_range_max"):
        runner.validate_e1_preprocessing_config(cfg, reference)


def test_synthetic_refit_matches_all_fitted_state_transforms_and_hash(tmp_path):
    rng = np.random.default_rng(42)
    train, val, test = (rng.normal(size=(n, 8)) for n in (50, 12, 17))
    train[:, 2] = 1.0
    reference = GlobalPreprocessor(angle_max=runner.E1_ANGLE_MAX).fit(train)
    fresh = GlobalPreprocessor(angle_max=runner.E1_ANGLE_MAX).fit(train.copy())
    assert reference._removed_cols == fresh._removed_cols == [2]
    for name in ("robust_scaler", "pca", "angle_scaler"):
        a, b = getattr(reference, name), getattr(fresh, name)
        assert a.get_params() == b.get_params()
        for field in vars(a):
            if isinstance(getattr(a, field), np.ndarray):
                np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
    for X in (train, val, test):
        a, b = reference.transform(X), fresh.transform(X)
        assert np.isfinite(a).all() and np.isfinite(b).all()
        assert a.dtype == b.dtype and a.tobytes() == b.tobytes()
    path_a, path_b = tmp_path / "e1.pkl", tmp_path / "e2.pkl"
    reference.save(str(path_a))
    fresh.save(str(path_b))
    assert runner.validate_preprocessing_hash(path_b, runner.sha256_file(path_a)) == runner.sha256_file(path_a)


def test_hash_guard_rejects_numeric_equivalence_with_different_serialization(tmp_path):
    train = np.random.default_rng(1).normal(size=(20, 7))
    a = GlobalPreprocessor(angle_max=runner.E1_ANGLE_MAX).fit(train)
    b = copy.deepcopy(a)
    b.audit_note = "metadata only"
    np.testing.assert_array_equal(a.transform(train), b.transform(train))
    p, q = tmp_path / "a.pkl", tmp_path / "b.pkl"
    a.save(str(p))
    b.save(str(q))
    with pytest.raises(runner.PreflightError, match="preprocessing artifact differs"):
        runner.validate_preprocessing_hash(q, runner.sha256_file(p))


def test_v1_config_and_failed_output_cannot_be_reused(project):
    root, config, output = project
    failed = root / "results/clean_revalidation/e2_rare_seed42"
    failed.mkdir()
    manifest = failed / "run_manifest.json"
    manifest.write_text('{"status":"FAILED"}', encoding="utf-8")
    before = manifest.read_bytes()
    with pytest.raises(runner.PreflightError, match="pinned E2 clean config"):
        runner._load_and_validate_config(root / runner.LEGACY_CONFIG_RELATIVE, 42, output, root)
    with pytest.raises(runner.PreflightError, match="exactly"):
        runner._load_and_validate_config(config, 123, failed, root)
    runner._load_and_validate_config(config, 123, output, root)
    assert manifest.read_bytes() == before and not output.exists()


def test_v2_dry_run_cannot_fit_compute_kernel_or_create_output(project, monkeypatch, capsys):
    root, config, output = project
    e1path = root / "results/clean_revalidation/e1_rare_seed123/run_manifest.json"
    e1path.parent.mkdir(parents=True)
    failed = root / "results/clean_revalidation/e2_rare_seed42"
    failed.mkdir()
    failed_manifest = failed / "run_manifest.json"
    failed_manifest.write_text('{"status":"FAILED"}', encoding="utf-8")
    clean_manifest = root / "clean_manifest.json"
    clean_manifest.write_text("{}", encoding="utf-8")
    clean = {"manifest_path": clean_manifest, "seed_dir": root,
             "artifact_sha256": {s:s for s in ("train", "validation", "test")},
             "source_sha256": {}, "class_names": runner.CATEGORIES, "class_supports": {},
             "overlaps": {"train-test":0}, "encoded_labels":{"train":np.repeat(np.arange(9), 10)}}
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    e1 = {"seed":123, "status":"COMPLETED", "preprocessing":{"fit_split":"train_only"},
          "preprocessing_artifact_sha256":"refhash", "config_snapshot":raw, "clean_manifest_sha256":runner.sha256_file(clean_manifest),
          "artifact_sha256":clean["artifact_sha256"],"class_names_order":runner.CATEGORIES,
          "class_supports":{}}
    e1path.write_text(json.dumps(e1), encoding="utf-8")
    before = {p: p.read_bytes() for p in (e1path, failed_manifest)}
    (root / "src").mkdir()
    (root / "src/quantum_kernel.py").write_text("# identity fixture", encoding="utf-8")
    from src import clean_e1_runner, quantum_kernel, federation
    from sklearn.svm import SVC
    def forbidden(*args, **kwargs):
        pytest.fail("dry-run reached fitting/kernel/landmark/execution")
    monkeypatch.setattr(clean_e1_runner, "validate_clean_artifacts", lambda *a, **kw:clean)
    monkeypatch.setattr(runner, "validate_e1_preprocessing_artifacts", lambda *a, **kw: {
        "sha256_matches_manifest": True, "splits": {"train": {}, "validation": {}, "test": {}}
    })
    monkeypatch.setattr(GlobalPreprocessor, "fit", forbidden)
    monkeypatch.setattr(SVC, "fit", forbidden)
    monkeypatch.setattr(quantum_kernel, "compute_kernel_matrix", forbidden)
    monkeypatch.setattr(federation.FedQKSVMServer, "initialize", forbidden)
    monkeypatch.setattr(runner, "execute_run", forbidden)
    real_validate = runner.validate_request
    monkeypatch.setattr(runner, "validate_request", lambda c,s,o:real_validate(c,s,o,root))
    assert runner.run_cli(["--config",str(config),"--seed","123","--output",str(output),"--dry-run"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["training_started"] is False and result["output_exists"] is False
    assert "seed123_reference_v2.yaml" in result["recommended_execute_command"]
    assert "e2_rare_seed123_attempt02" in result["recommended_execute_command"]
    assert "e2_rare_seed123" in result["recommended_execute_command"]
    assert not output.exists()
    assert all(p.read_bytes() == value for p,value in before.items())
