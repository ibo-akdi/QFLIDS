"""E3 Dirichlet non-IID federated arms under a larger optimisation budget.

Same inputs as the clean E3 runner (E1 encoded splits, class-wise Dirichlet
partition from src.data_pipeline, E3 configuration); only the federated budget
is varied. With the recorded budget (5 rounds x 3 steps, eta = lambda = 0.2,
64-row working sets) it must reproduce the recorded E3 test Macro-F1 values.

Usage (from the repository root):
  python results/ablation_review_20261130/fed_budget_e3.py --seed 42 --alpha 1 \
      --agg fed_sample --rounds 5 --local-steps 3 --lr 0.2 --reg 0.2 --subsample 64 --out x.json
"""
from __future__ import annotations

import argparse, copy, json, os, random, sys, tempfile, time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.config import CATEGORIES, load_config  # noqa: E402
from src.data_pipeline import dirichlet_partition  # noqa: E402
from src.federation import run_federated_experiment  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--agg", default="fed_sample")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--local-steps", type=int, default=3)
    ap.add_argument("--lr", type=float, default=0.2)
    ap.add_argument("--reg", type=float, default=0.2)
    ap.add_argument("--subsample", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.chdir(REPO)
    s = a.seed
    cfg = load_config(str(REPO / "configs" / "e3_clean_noniid_reference.yaml"))
    cfg.data.random_seed = s; cfg.svm.random_state = s; cfg.federated.random_seed = s
    cfg.federated.dirichlet_alpha = a.alpha
    enc = np.load(REPO / "results" / "clean_revalidation" / f"e1_rare_seed{s}" / "data"
                  / "clean_encoded_splits.npz", allow_pickle=False)
    Xtr, Xv, Xte = enc["Ztr"], enc["Zv"], enc["Zte"]
    ytr, yv, yte = enc["ytr"], enc["yv"], enc["yte"]
    sentinel = np.arange(len(ytr), dtype=np.int64)[:, None]
    _, info = dirichlet_partition(sentinel, ytr, n_clients=3, alpha=a.alpha, seed=s,
                                  class_names=CATEGORIES)
    clients = [(Xtr[np.asarray(ix, dtype=int)], ytr[np.asarray(ix, dtype=int)])
               for ix in info["indices_by_client"]]
    assert sum(len(c[1]) for c in clients) == len(ytr)
    random.seed(s); np.random.seed(s)
    fc = copy.deepcopy(cfg.federated); fc.aggregation = a.agg
    fc.local_epochs = a.local_steps; fc.learning_rate = a.lr
    fc.regularization = a.reg; fc.n_rounds = a.rounds
    tmp = Path(tempfile.mkdtemp(prefix=f"fedbudget_e3_{s}_"))
    t0 = time.perf_counter()
    r = run_federated_experiment(
        client_datasets=clients, X_train_enc=Xtr, y_train=ytr, X_val_enc=Xv, y_val=yv,
        X_test_enc=Xte, y_test=yte, class_names=CATEGORIES, n_rounds=a.rounds,
        C=cfg.svm.C, n_qubits=4, aggregation=a.agg, class_weight_exp=0.5,
        noise_weight_exp=0.5, privacy_mode="locality", kernel_subsample=a.subsample,
        max_sv=16, seed=s, results_dir=str(tmp / a.agg), checkpoint_every=10 ** 6,
        optimizer="sgd", local_epochs=a.local_steps, learning_rate=a.lr,
        regularization=a.reg, multiclass_strategy="crammer_singer",
        federated_config=fc, landmark_source="synthetic", angle_min=0.0,
        angle_max=3.14159265358979, select_best_validation_checkpoint=True,
        validation_tiebreak_balanced_accuracy=True,
        best_checkpoint_path=str(tmp / a.agg / "sel_{round:02d}.pkl"),
    )
    tm = r.get("test_metrics") or {}
    out = {"seed": s, "alpha": a.alpha, "agg": a.agg, "rounds": a.rounds,
           "local_steps": a.local_steps, "lr": a.lr, "reg": a.reg, "subsample": a.subsample,
           "best_validation_round": r.get("best_validation_round"),
           "best_validation_macro_f1": r.get("best_validation_macro_f1"),
           "test_macro_f1": tm.get("macro_f1"),
           "test_balanced_accuracy": tm.get("balanced_accuracy"),
           "sec": round(time.perf_counter() - t0, 1)}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    main()
