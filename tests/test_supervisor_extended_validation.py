import hashlib
import json
import pickle
from pathlib import Path

import numpy as np
import pytest
from sklearn.svm import SVC

from SUPERVISOR_EXTENDED_VALIDATION import model_cell_runner as runner


def test_immutable_estimator_checkpoint_and_state_fingerprint(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "OUT", tmp_path, raising=False)
    X = np.asarray([[0.0, 0.0], [0.1, 0.2], [1.0, 1.0], [0.9, 0.8]])
    y = np.asarray([0, 0, 1, 1])
    model = SVC(kernel="linear", random_state=11).fit(X, y)
    path = tmp_path / "estimator.pkl"
    metadata = {"seed": 11, "test_used_for_selection": False}
    record = runner.persist_estimator(model, path, metadata)
    loaded = pickle.loads(path.read_bytes())
    assert record["checkpoint_file_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert record["model_state_sha256"] == runner.state_fingerprint(loaded)
    assert json.loads(json.dumps(record))["test_used_for_selection"] is False
    with pytest.raises(FileExistsError):
        runner.persist_estimator(model, path, metadata)


def test_fixed_class_metrics_preserve_nine_label_scope():
    y_true = np.asarray([0, 1, 1, 8])
    y_pred = np.asarray([0, 0, 1, 8])
    result = runner.metrics(y_true, y_pred)
    assert len(result["per_class"]) == 9
    assert np.asarray(result["confusion_matrix"]).shape == (9, 9)
    assert result["per_class"]["Malware"]["support"] == 1


def test_exact_quantum_kernel_limit_is_explicit_in_protocol_config():
    config = json.loads((runner.ROOT / "SUPERVISOR_EXTENDED_VALIDATION/experiment_config.json").read_text())
    assert config["central_models"]["quantum_exact_svc_pca4"]["planned_max_train_size"] == 1200


def test_e2_extension_checkpoint_uses_immutable_round_file_and_single_alias(tmp_path):
    from types import SimpleNamespace
    from SUPERVISOR_EXTENDED_VALIDATION.run_e2_extended_federated import install_immutable_checkpoint_hooks

    calls = []
    def persist(path, payload):
        calls.append(Path(path).name)
        target = Path(path).with_name(Path(path).name.replace("{round:02d}", f"{payload['round']:02d}"))
        if target.exists():
            raise FileExistsError(target)
        target.write_bytes(f"round={payload['round']}".encode())

    def validate(path, *, expected_round, **kwargs):
        assert path.read_bytes() == f"round={expected_round}".encode()
        return "checkpoint-sha", {"round": expected_round}

    fed = SimpleNamespace(persist_validation_checkpoint=persist)
    runner_module = SimpleNamespace(validate_selected_checkpoint=validate)
    install_immutable_checkpoint_hooks(fed, runner_module)
    selected = tmp_path / "selected_validation_checkpoint.pkl"
    fed.persist_validation_checkpoint(str(selected), {"round": 3})
    fed.persist_validation_checkpoint(str(selected), {"round": 4})
    assert calls == ["selected_validation_checkpoint_round_{round:02d}.pkl"] * 2
    assert not selected.exists()
    assert (tmp_path / "selected_validation_checkpoint_round_03.pkl").read_bytes() == b"round=3"
    assert (tmp_path / "selected_validation_checkpoint_round_04.pkl").read_bytes() == b"round=4"
    runner_module.validate_selected_checkpoint(selected, expected_round=4)
    assert selected.read_bytes() == b"round=4"
    with pytest.raises(FileExistsError):
        selected.open("xb")
