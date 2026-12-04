"""Federated E2 arms under a larger optimisation budget (Section 4.7 supplement).

Uses the project's own pipeline (src.data_pipeline, src.federation) with the
clean Rare-Class splits and the E2 configuration. Only the federated budget
(rounds, local steps, learning rate, L2 strength, working-set size) is varied.
Run with --budget recorded first: it must reproduce the recorded E2 test
Macro-F1 values exactly before any other budget is interpreted.

Usage (from the repository root):
  python results/ablation_review_20261130/fed_budget.py --seed 42 --agg fed_sample \
      --rounds 5 --local-steps 3 --lr 0.2 --reg 0.2 --subsample 64 --out /tmp/x.json
"""
from __future__ import annotations

import argparse, copy, json, random, sys, tempfile, time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.config import CATEGORIES, load_config  # noqa: E402
from src.data_pipeline import build_quantum_dataset, iid_partition_indices  # noqa: E402
from src.federation import run_federated_experiment  # noqa: E402

CFG = {42: "e2_clean_rare_seed42_reference_v2.yaml",
       123: "e2_clean_rare_seed123_reference_v2.yaml",
       2026: "e2_clean_rare_seed2026_reference.yaml"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--agg", default="fed_sample")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--local-steps", type=int, default=3)
    ap.add_argument("--lr", type=float, default=0.2)
    ap.add_argument("--reg", type=float, default=0.2)
    ap.add_argument("--subsample", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import os
    os.chdir(REPO)
    cfg = load_config(str(REPO / "configs" / CFG[a.seed]))
    s = a.seed
    cfg.data.random_seed = s; cfg.federated.random_seed = s; cfg.svm.random_state = s
    tmp = Path(tempfile.mkdtemp(prefix=f"fedbudget_{s}_"))
    ds = build_quantum_dataset(cfg.data, seed=s, results_dir=str(tmp / "data"),
                               preprocessor_save_path=str(tmp / "data" / "preprocessor.pkl"))
    assert list(ds["class_names"]) == CATEGORIES
    y = np.asarray(ds["y_train"])
    idx = iid_partition_indices(y, n_clients=3, seed=s)
    clients = [(ds["X_train_enc"][i], y[i]) for i in idx]
    random.seed(s); np.random.seed(s)
    fc = copy.deepcopy(cfg.federated); fc.aggregation = a.agg
    # run_federated_experiment reads these four values from federated_config,
    # so the budget must be set here (the keyword arguments are overridden).
    fc.local_epochs = a.local_steps; fc.learning_rate = a.lr
    fc.regularization = a.reg; fc.n_rounds = a.rounds
    t0 = time.perf_counter()
    r = run_federated_experiment(
        client_datasets=clients, X_train_enc=ds["X_train_enc"], y_train=y,
        X_val_enc=ds["X_val_enc"], y_val=ds["y_val"],
        X_test_enc=ds["X_test_enc"], y_test=ds["y_test"],
        class_names=list(ds["class_names"]), n_rounds=a.rounds, C=cfg.svm.C,
        aggregation=a.agg, privacy_mode=cfg.privacy.mode,
        kernel_subsample=a.subsample, max_sv=16, landmark_source="synthetic",
        seed=s, results_dir=str(tmp / a.agg), federated_config=fc,
        optimizer="sgd", local_epochs=a.local_steps, learning_rate=a.lr,
        regularization=a.reg, multiclass_strategy="crammer_singer",
        angle_min=cfg.data.angle_range_min, angle_max=cfg.data.angle_range_max,
        select_best_validation_checkpoint=True,
        validation_tiebreak_balanced_accuracy=True,
        best_checkpoint_path=str(tmp / a.agg / "sel.pkl"),
        checkpoint_every=10 ** 6,
    )
    tm = r.get("test_metrics") or {}
    rm = r.get("round_metrics") or []
    out = {"seed": s, "agg": a.agg, "rounds": a.rounds, "local_steps": a.local_steps,
           "lr": a.lr, "reg": a.reg, "subsample": a.subsample,
           "best_validation_round": r.get("best_validation_round"),
           "best_validation_macro_f1": r.get("best_validation_macro_f1"),
           "test_macro_f1": tm.get("macro_f1"), "test_balanced_accuracy": tm.get("balanced_accuracy"),
           "val_curve": [m.get("val_macro_f1", m.get("validation_macro_f1")) for m in rm],
           "sec": round(time.perf_counter() - t0, 1)}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "val_curve"}))


if __name__ == "__main__":
    main()
