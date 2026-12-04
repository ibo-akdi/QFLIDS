"""Run separate, software-simulated NISQ channel sweeps on fixed subsets.

Utility metrics are exploratory because the configured kernel subset is small;
no hardware calibration or real-device claim is made.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score,
)
from sklearn.svm import SVC

from src.config import load_config
from src.data_pipeline import build_quantum_dataset, stratified_sample_indices
from src.quantum_kernel import (
    NISQNoiseConfig, compute_kernel_matrix, compute_kernel_metrics,
    validate_kernel_matrix,
)


def _paths() -> tuple[Path, Path, Path]:
    for root in (ROOT.parent / "CICIOT23", ROOT.parent.parent / "CICIOT23"):
        p = (root / "train" / "train.csv", root / "validation" / "validation.csv",
             root / "test" / "test.csv")
        if all(value.is_file() for value in p):
            return p
    raise FileNotFoundError("CICIoT2023 split CSVs not found")


def _digest(X: np.ndarray, y: np.ndarray) -> str:
    h = hashlib.sha256()
    for value in (X, y):
        array = np.ascontiguousarray(value)
        h.update(str(array.shape).encode())
        h.update(array.tobytes())
    return h.hexdigest()


def _scenario_grid(cfg: dict) -> list[tuple[str, NISQNoiseConfig]]:
    scenarios = [("clean", NISQNoiseConfig(
        p_depolarizing=0.0, p_phase_damping=0.0,
        p_amplitude_damping=0.0, p_readout_error=0.0, seed=0,
    ))]
    entries = cfg["noise_models"]
    channel_params = {
        "depolarizing": "p_depolarizing",
        "phase_damping": "p_phase_damping",
        "amplitude_damping": "p_amplitude_damping",
        "readout_bit_flip": "p_readout_error",
    }
    for channel, parameter in channel_params.items():
        for level in entries[channel]["levels"]:
            if float(level) == 0.0:
                continue
            kw = {"p_depolarizing": 0.0, "p_phase_damping": 0.0,
                  "p_amplitude_damping": 0.0, "p_readout_error": 0.0,
                  "n_shots": 0}
            kw[parameter] = float(level)
            scenarios.append((f"{channel}_{level:g}", NISQNoiseConfig(**kw)))
    for shots in entries["finite_shots"]["levels"]:
        if int(shots) <= 0:
            continue
        scenarios.append((f"finite_shots_{int(shots)}", NISQNoiseConfig(
            p_depolarizing=0.0, p_phase_damping=0.0,
            p_amplitude_damping=0.0, p_readout_error=0.0,
            n_shots=int(shots),
        )))
    return scenarios


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/academic_rare_class.yaml")
    parser.add_argument("--noise-config", default=(
        "configs/extended_validation/nisq_and_heterogeneous_noise.yaml"
    ))
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--results-dir", required=True)
    args = parser.parse_args()
    output = Path(args.results_dir).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / "execution_status.json"
    status_path.write_text(json.dumps({"status": "running"}, indent=2), encoding="utf-8")
    base = load_config(args.config)
    noise_cfg = yaml.safe_load(Path(args.noise_config).read_text(encoding="utf-8"))
    seeds = args.seeds or [int(value) for value in noise_cfg["seeds"]]
    sample_n = int(base.quantum.n_noise_samples)
    test_n = int(base.quantum.n_noise_test_samples)
    grid = _scenario_grid(noise_cfg)
    train_path, val_path, test_path = _paths()
    all_rows = []
    seed_sources = []

    for seed in seeds:
        run_dir = output / f"seed_{seed}"
        run_dir.mkdir()
        cfg = load_config(args.config)
        cfg.data.train_csv, cfg.data.val_csv, cfg.data.test_csv = map(
            str, (train_path, val_path, test_path)
        )
        cfg.data.random_seed = int(seed)
        data = build_quantum_dataset(
            cfg.data, seed=seed, results_dir=str(run_dir / "dataset"),
            preprocessor_save_path=str(run_dir / "preprocessor.pkl"),
        )
        train_idx = stratified_sample_indices(
            data["y_train"], sample_n, seed=seed + 101, min_per_class=1
        )
        test_idx = stratified_sample_indices(
            data["y_test"], test_n, seed=seed + 202, min_per_class=1
        )
        Xtr, ytr = data["X_train_enc"][train_idx], data["y_train"][train_idx]
        Xte, yte = data["X_test_enc"][test_idx], data["y_test"][test_idx]
        (run_dir / "sample_indices.json").write_text(json.dumps({
            "train_indices_in_sampled_split": train_idx.tolist(),
            "test_indices_in_sampled_split": test_idx.tolist(),
            "train_support": {name: int(np.sum(ytr == i))
                              for i, name in enumerate(data["class_names"])},
            "test_support": {name: int(np.sum(yte == i))
                             for i, name in enumerate(data["class_names"])},
            "train_digest": _digest(Xtr, ytr), "test_digest": _digest(Xte, yte),
            "sampling_note": "small stratified kernel diagnostic subset; not a full-test performance estimate",
        }, indent=2, ensure_ascii=False), encoding="utf-8")

        K_clean, clean_time = compute_kernel_matrix(
            Xtr, show_progress=False, desc=f"clean-{seed}-train"
        )
        rows = []
        for name, profile in grid:
            started = time.perf_counter()
            profile.seed = int(seed + len(rows) * 17)
            if name == "clean":
                Ktr = K_clean
                train_kernel_sec = clean_time
                Kte, test_kernel_sec = compute_kernel_matrix(
                    Xte, Xtr, show_progress=False, desc=f"clean-{seed}-test"
                )
            else:
                Ktr, train_kernel_sec = compute_kernel_matrix(
                    Xtr, noise_cfg=profile, show_progress=False,
                    desc=f"{name}-{seed}-train",
                )
                from dataclasses import replace
                test_profile = replace(profile, seed=profile.seed + 1)
                Kte, test_kernel_sec = compute_kernel_matrix(
                    Xte, Xtr, noise_cfg=test_profile, show_progress=False,
                    desc=f"{name}-{seed}-test",
                )
            validation = validate_kernel_matrix(Ktr, label=f"{name} train Gram")
            kernel_diagnostics = compute_kernel_metrics(
                K_clean, Ktr, ytr, label=f"{name} train Gram"
            )
            model = SVC(kernel="precomputed", C=cfg.svm.C,
                        class_weight="balanced", probability=False,
                        decision_function_shape="ovr", random_state=seed)
            model.fit(Ktr, ytr)
            pred = model.predict(Kte)
            labels = np.arange(len(data["class_names"]))
            row = {
                "seed": int(seed), "scenario": name,
                "noise_config": profile.to_dict(),
                "accuracy": float(accuracy_score(yte, pred)),
                "balanced_accuracy": float(balanced_accuracy_score(yte, pred)),
                "macro_f1": float(f1_score(yte, pred, labels=labels,
                                            average="macro", zero_division=0)),
                "class_report": classification_report(
                    yte, pred, labels=labels, target_names=data["class_names"],
                    output_dict=True, zero_division=0,
                ),
                "confusion_matrix": confusion_matrix(yte, pred, labels=labels).tolist(),
                "kernel_diagnostics": kernel_diagnostics,
                "train_validation": validation,
                "kernel_train_sec": float(train_kernel_sec),
                "kernel_test_sec": float(test_kernel_sec),
                "runtime_sec": float(time.perf_counter() - started),
                "train_support": {name: int(np.sum(ytr == i))
                                  for i, name in enumerate(data["class_names"])},
                "test_support": {name: int(np.sum(yte == i))
                                 for i, name in enumerate(data["class_names"])},
                "status": "completed",
            }
            rows.append(row)
            all_rows.append(row)
            (run_dir / f"scenario_{len(rows):02d}.json").write_text(
                json.dumps(row, indent=2, ensure_ascii=False, default=str),
                encoding="utf-8",
            )
        seed_sources.append({
            "seed": int(seed), "train_digest": _digest(Xtr, ytr),
            "test_digest": _digest(Xte, yte),
            "sample_train_rows": len(ytr), "sample_test_rows": len(yte),
        })

    flat = []
    for row in all_rows:
        flat.append({key: value for key, value in row.items()
                     if key not in {"class_report", "confusion_matrix",
                                    "kernel_diagnostics", "train_validation", "noise_config",
                                    "train_support", "test_support"}})
    raw = pd.DataFrame(flat)
    raw.to_csv(output / "raw_results.csv", index=False)
    numeric = ["accuracy", "balanced_accuracy", "macro_f1", "runtime_sec",
               "kernel_train_sec", "kernel_test_sec"]
    summary_rows = []
    for scenario, group in raw.groupby("scenario", sort=False):
        row = {"scenario": scenario, "n_seeds": int(group.seed.nunique())}
        for metric in numeric:
            values = pd.to_numeric(group[metric], errors="coerce").dropna()
            row[f"{metric}_mean"] = float(values.mean()) if len(values) else None
            row[f"{metric}_sample_sd"] = (
                float(values.std(ddof=1)) if len(values) > 1 else None
            )
        summary_rows.append(row)
    pd.DataFrame(summary_rows).to_csv(output / "summary.csv", index=False)
    wide = raw.pivot(index="seed", columns="scenario", values=[
        "balanced_accuracy", "macro_f1"
    ])
    paired_rows = []
    for scenario, _ in grid[1:]:
        for seed in wide.index:
            paired_rows.append({
                "seed": int(seed), "scenario": scenario,
                "balanced_accuracy_minus_clean": float(
                    wide.loc[seed, ("balanced_accuracy", scenario)]
                    - wide.loc[seed, ("balanced_accuracy", "clean")]
                ),
                "macro_f1_minus_clean": float(
                    wide.loc[seed, ("macro_f1", scenario)]
                    - wide.loc[seed, ("macro_f1", "clean")]
                ),
            })
    pd.DataFrame(paired_rows).to_csv(output / "paired_differences.csv", index=False)
    (output / "run_manifest.json").write_text(json.dumps({
        "experiment": "separate PennyLane mixed-state NISQ channel sweeps",
        "base_config": str(Path(args.config).resolve()),
        "noise_config": str(Path(args.noise_config).resolve()),
        "seeds": [int(value) for value in seeds],
        "sample_sizes": {"train": sample_n, "test": test_n},
        "fixed_model": {"type": "precomputed-kernel SVC", "C": cfg.svm.C,
                        "class_weight": "balanced"},
        "scenario_names": [name for name, _ in grid],
        "validation_selection": "none; C and kernel protocol fixed in advance",
        "simulation_only": True, "hardware_calibrated": False,
        "kernel_psd_guaranteed": False,
        "seed_sources": seed_sources,
        "support_limit": "Small subset sizes make utility metrics descriptive, not academic benchmark estimates.",
        "completion_status": "success",
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    status_path.write_text(json.dumps({"status": "success", "scenarios": len(all_rows), "seeds": [int(v) for v in seeds]}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        import traceback
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--results-dir", required=True)
        known, _ = parser.parse_known_args()
        failed_output = Path(known.results_dir).resolve()
        if failed_output.exists():
            (failed_output / "execution_status.json").write_text(json.dumps({
                "status": "failed", "error": repr(exc), "traceback": traceback.format_exc()
            }, indent=2), encoding="utf-8")
        raise
