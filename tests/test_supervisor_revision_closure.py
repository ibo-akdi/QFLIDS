import json
import shutil

import numpy as np
import pytest

from src import federation
from src.data_pipeline import LABEL_TAXONOMY
from SUPERVISOR_REVISION.private_audit_store import (
    dpapi_protect, dpapi_unprotect, prepare_private_directory, write_encrypted_json,
)
from SUPERVISOR_REVISION.run_e2_five_seed_federated import (
    ReadinessError, standardize_locality_metrics, validate_arrays, validate_protocol,
)


def test_secure_update_audit_is_opt_in_and_contains_statistics_only(monkeypatch):
    monkeypatch.setattr(federation, "calibrate_analytic_gaussian_sigma", lambda *_: 3.0)
    w, b, normal = federation.privatize_client_model_delta(
        np.array([[2.0, 0.0]]), np.array([0.0]), epsilon=1.0, delta=1e-5,
        clip_norm=1.0, rounds=1, round_num=1, randomness_mode="secure")
    assert np.isfinite(w).all() and np.isfinite(b).all()
    assert "mechanism_audit" not in normal
    _, _, audited = federation.privatize_client_model_delta(
        np.array([[2.0, 0.0]]), np.array([0.0]), epsilon=1.0, delta=1e-5,
        clip_norm=1.0, rounds=1, round_num=1, randomness_mode="secure",
        audit_telemetry=True)
    telemetry = audited["mechanism_audit"]
    assert telemetry["clipping_applied"] is True
    assert telemetry["preclip_norm"] == pytest.approx(2.0)
    assert telemetry["postclip_norm"] == pytest.approx(1.0)
    assert telemetry["noise_std"] == 3.0
    assert telemetry["phase_order"][:3] == ["local_sgd", "joint_model_delta", "l2_clip"]
    assert telemetry["phase_order"][-1] == "uniform_aggregate"
    assert not any("vector" in key or "seed" in key or "state" in key
                   for key in telemetry)
    assert len(telemetry) < 12


@pytest.mark.skipif(__import__("os").name != "nt", reason="DPAPI and NTFS ACL check requires Windows")
def test_private_audit_store_dpapi_and_acl(tmp_path):
    directory = tmp_path / "private-audit"
    prepare_private_directory(directory, create=True)
    sample = b"synthetic telemetry only"
    assert dpapi_unprotect(dpapi_protect(sample)) == sample
    destination = directory / "telemetry.dpapi"
    digest = write_encrypted_json(destination, {"aggregate": {"norm_mean": 4.2}})
    stored = destination.read_bytes()
    assert stored.startswith(b"QFLDPAPI1\0")
    assert b"norm_mean" not in stored
    assert len(digest) == 64


def _synthetic_splits():
    # One representative source label for each fixed mapped class.
    representatives = {
        "Benign": "BenignTraffic", "DDoS": "DDoS-SYN_Flood", "DoS": "DoS-SYN_Flood",
        "Mirai": "Mirai-udpplain", "Recon": "Recon-PortScan",
        "Spoofing": "MITM-ArpSpoofing", "Web": "XSS",
        "BruteForce": "DictionaryBruteForce", "Malware": "Backdoor_Malware",
    }
    assert {LABEL_TAXONOMY[v] for v in representatives.values()} == set(representatives)
    arrays = {}
    for split, n in (("train", 600), ("validation", 1000), ("test", 5000)):
        xkey = {"train": "X_train", "validation": "X_validation", "test": "X_test"}[split]
        lkey = {"train": "raw_labels_train", "validation": "raw_labels_validation", "test": "raw_labels_test"}[split]
        ikey = {"train": "feature_ids_train", "validation": "feature_ids_validation", "test": "feature_ids_test"}[split]
        classes = list(representatives.values())
        labels = np.asarray([classes[i % len(classes)] for i in range(n)])
        arrays[xkey] = np.zeros((n, 46), dtype=float)
        arrays[lkey] = labels
        arrays[ikey] = np.asarray([f"{split}-{i}" for i in range(n)])
    return arrays


def test_e2_synthetic_split_validation_and_overlap_rejection():
    arrays = _synthetic_splits()
    result = validate_arrays(arrays, [f"f{i}" for i in range(46)])
    assert result["sizes"] == {"train": 600, "validation": 1000, "test": 5000}
    assert not any(result["overlaps"].values())
    assert len(result["class_names"]) == 9
    arrays["feature_ids_validation"][0] = arrays["feature_ids_train"][0]
    with pytest.raises(ReadinessError, match="overlap"):
        validate_arrays(arrays, [f"f{i}" for i in range(46)])


@pytest.mark.parametrize("seed", [31415, 27182])
def test_new_seed_e2_preflight_is_allowlisted_and_dry_run_is_read_only(seed, tmp_path):
    # Mirror only the small clean package needed for read-only preflight into
    # pytest's isolated workspace. Never use a completed experiment output.
    from SUPERVISOR_REVISION.run_e2_five_seed_federated import (
        DATA_DIR, SAMPLE_MANIFEST, TEMPLATE_CONFIG,
    )
    source_root = __import__("SUPERVISOR_REVISION.run_e2_five_seed_federated",
                             fromlist=["ROOT"]).ROOT
    source_data = source_root / DATA_DIR
    test_data = tmp_path / DATA_DIR
    test_data.mkdir(parents=True)
    for name in ("data_manifest.json", f"seed{seed}_train600.manifest.json",
                 f"seed{seed}_train600.npz"):
        shutil.copy2(source_data / name, test_data / name)
    test_config = tmp_path / TEMPLATE_CONFIG
    test_config.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_root / TEMPLATE_CONFIG, test_config)
    bundle = validate_protocol(seed, root=tmp_path)
    assert bundle["protocol_checks"] and all(bundle["protocol_checks"].values())
    assert bundle["output"].name == ({31415: "seed31415_attempt02", 27182: "seed27182_attempt01"}[seed])
    assert not bundle["output"].exists()


@pytest.mark.parametrize("seed", [31415, 27182])
def test_completed_new_seed_e2_output_is_fail_closed(seed):
    with pytest.raises(ReadinessError, match="already exists"):
        validate_protocol(seed)


def test_unapproved_e2_seed_is_rejected():
    with pytest.raises(ReadinessError, match="[Oo]nly supervisor extension seeds"):
        validate_protocol(42)


def test_locality_metrics_encode_unused_infinite_dp_budget_as_null():
    value = standardize_locality_metrics({"dp_epsilon": float("inf"), "accuracy": 0.5})
    assert value == {"dp_epsilon": None, "accuracy": 0.5}
    with pytest.raises(ReadinessError, match="Non-finite"):
        standardize_locality_metrics({"macro_f1": float("nan")})

