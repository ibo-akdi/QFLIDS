"""Three-seed controlled E6 measurement readout-noise validation."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.e6_nystrom import effective_rank, overlap_outcome_distributions, readout_likelihood
from src.quantum_kernel import NISQNoiseConfig

SOURCE_ROOT = ROOT / "results/e4_aggregation_multiseed_seed42_123_2026_20261020"
OUT = Path(os.environ.get(
    "QFL_E6_MULTI_OUTPUT_DIR",
    str(ROOT / "results/e6_nystrom_readout_multiseed_42_123_2026_20261021"),
))
SEEDS = [42, 123, 2026]
LEVELS = [0.0, 0.001, 0.01, 0.05, 0.1]
C_CANDIDATES = [0.1, 1.0, 5.0, 10.0]


class RssPeak:
    def __init__(self, interval=0.05):
        self.process = psutil.Process(os.getpid())
        self.interval = interval
        self.peak = 0
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self.stop_event.is_set():
            try:
                self.peak = max(self.peak, self.process.memory_info().rss)
            except psutil.Error:
                pass
            self.stop_event.wait(self.interval)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop_event.set()
        self.thread.join()


def sha256_array(array):
    array = np.ascontiguousarray(array)
    h = hashlib.sha256()
    h.update(str(array.shape).encode("ascii"))
    h.update(array.dtype.str.encode("ascii"))
    h.update(array.tobytes())
    return h.hexdigest()


def seed_data(seed):
    directory = SOURCE_ROOT / f"seed_{seed}"
    archive = directory / "fixed_splits_and_map.npz"
    manifest_path = directory / "seed_manifest.json"
    if not archive.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f"Fixed seed-{seed} archive or manifest missing")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    z = np.load(archive)
    if manifest.get("seed") != seed or manifest.get("sizes") != [600, 1000, 5000]:
        raise ValueError(f"Seed {seed}: split manifest mismatch")
    if [len(z[k]) for k in ("ytr", "yv", "yte")] != [600, 1000, 5000]:
        raise ValueError(f"Seed {seed}: expected split sizes do not match archive")
    if z["landmarks"].shape != (16, 4):
        raise ValueError(f"Seed {seed}: expected exactly 16 four-feature landmarks")
    return z, manifest, archive


def main():
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite an existing E6 result folder: {OUT}")
    OUT.mkdir(parents=True)
    all_rows, seed_manifests, seed_summaries = [], {}, {}
    wall_started = time.perf_counter()
    with RssPeak() as rss_peak:
        for seed in SEEDS:
            seed_started = time.perf_counter()
            z, source_manifest, archive = seed_data(seed)
            Xtr, ytr = z["Ztr"], z["ytr"]
            Xv, yv = z["Zv"], z["yv"]
            Xte, yte = z["Zte"], z["yte"]
            landmarks = z["landmarks"]
            names = [str(x) for x in z["names"]]

            precompute_started = time.perf_counter()
            Dtr_f, Dtr_r = overlap_outcome_distributions(Xtr, landmarks)
            Dv_f, Dv_r = overlap_outcome_distributions(Xv, landmarks)
            Dte_f, Dte_r = overlap_outcome_distributions(Xte, landmarks)
            Dmm_f, Dmm_r = overlap_outcome_distributions(landmarks, landmarks)
            shared_distribution_sec = time.perf_counter() - precompute_started
            seed_rows, details = [], {}
            ideal_train_gram = None

            for p in LEVELS:
                scenario_started = time.perf_counter()
                noise_cfg = NISQNoiseConfig(
                    p_depolarizing=0.0, p_phase_damping=0.0,
                    p_amplitude_damping=0.0, p_readout_error=p,
                    n_shots=0, seed=seed,
                )
                likelihood = readout_likelihood(p)
                Kmm_forward = np.einsum("ijb,b->ij", Dmm_f, likelihood)
                Kmm_reverse = np.einsum("ijb,b->ij", Dmm_r, likelihood)
                direction_asymmetry = float(np.max(np.abs(Kmm_forward - Kmm_reverse)))
                Kmm = (Kmm_forward + Kmm_reverse) * 0.5
                symmetry_error = float(np.max(np.abs(Kmm - Kmm.T)))
                Kmm = (Kmm + Kmm.T) * 0.5
                eigvals, eigvecs = np.linalg.eigh(Kmm)
                threshold = max(1e-10, 1e-8 * max(float(eigvals[-1]), 0.0))
                retained = eigvals > threshold
                if not retained.any():
                    raise ValueError(f"Seed {seed}, p={p}: no positive Kmm spectrum")
                transform = (eigvecs[:, retained] / np.sqrt(eigvals[retained])) @ eigvecs[:, retained].T

                def cross_features(forward, reverse):
                    direct = np.einsum("ijb,b->ij", (forward + reverse) * 0.5, likelihood)
                    return direct @ transform

                Ftr = cross_features(Dtr_f, Dtr_r)
                Fv = cross_features(Dv_f, Dv_r)
                Fte = cross_features(Dte_f, Dte_r)
                Gtr, Gv, Gte = Ftr @ Ftr.T, Fv @ Ftr.T, Fte @ Ftr.T
                if not all(np.isfinite(a).all() for a in (Kmm, Ftr, Fv, Fte, Gtr, Gv, Gte)):
                    raise FloatingPointError(f"Seed {seed}, p={p}: non-finite kernel/feature values")
                gram_symmetry_error = float(np.max(np.abs(Gtr - Gtr.T)))
                if gram_symmetry_error > 1e-8:
                    raise ValueError(f"Seed {seed}, p={p}: approximate train Gram is asymmetric")

                # Approximation diagnostic is confined to a reproducible 64-row
                # sample from training data. Validation/test are never used.
                sample_ids = np.random.default_rng(seed).choice(len(Xtr), 64, replace=False)
                Dsample_f, Dsample_r = overlap_outcome_distributions(Xtr[sample_ids], Xtr[sample_ids])
                Ksample_f = np.einsum("ijb,b->ij", Dsample_f, likelihood)
                Ksample_r = np.einsum("ijb,b->ij", Dsample_r, likelihood)
                Ksample = (Ksample_f + Ksample_r) * 0.5
                Ksample = (Ksample + Ksample.T) * 0.5
                Gsample = Gtr[np.ix_(sample_ids, sample_ids)]
                approximation_error = float(np.linalg.norm(Ksample - Gsample, "fro") /
                                             max(np.linalg.norm(Ksample, "fro"), 1e-12))

                val_candidates = []
                for C in C_CANDIDATES:
                    candidate = SVC(kernel="precomputed", C=C, class_weight="balanced",
                                    decision_function_shape="ovr", random_state=seed)
                    candidate.fit(Gtr, ytr)
                    val_pred = candidate.predict(Gv)
                    val_candidates.append({"C": C, "validation_macro_f1": float(
                        f1_score(yv, val_pred, average="macro", zero_division=0))})
                best = max(val_candidates, key=lambda r: (r["validation_macro_f1"], -r["C"]))
                model = SVC(kernel="precomputed", C=best["C"], class_weight="balanced",
                            decision_function_shape="ovr", random_state=seed)
                model.fit(Gtr, ytr)
                pred = model.predict(Gte)
                labels = np.arange(len(names))
                cm = confusion_matrix(yte, pred, labels=labels)
                report = classification_report(yte, pred, labels=labels,
                                               target_names=names, output_dict=True,
                                               zero_division=0)
                gram_eig = np.linalg.eigvalsh((Gtr + Gtr.T) * 0.5)
                if ideal_train_gram is None:
                    ideal_train_gram = Gtr.copy()
                similarity = float(np.sum(ideal_train_gram * Gtr) /
                                   max(np.linalg.norm(ideal_train_gram, "fro") *
                                       np.linalg.norm(Gtr, "fro"), 1e-12))
                per_class = {name: {metric: report[name][metric] for metric in
                             ("precision", "recall", "f1-score", "support")}
                             for name in names}
                scenario_sec = time.perf_counter() - scenario_started
                # Shared circuit distributions are amortized across the five
                # readout settings for comparable per-level timing.
                row = {
                    "seed": seed, "p_readout_error": p,
                    "accuracy": float(accuracy_score(yte, pred)),
                    "balanced_accuracy": float(balanced_accuracy_score(yte, pred)),
                    "macro_f1": float(f1_score(yte, pred, average="macro", zero_division=0)),
                    "validation_macro_f1": best["validation_macro_f1"],
                    "selected_C": best["C"],
                    "predicted_class_count": int(np.unique(pred).size),
                    "predicted_class_support": json.dumps({names[i]: int((pred == i).sum())
                                                           for i in labels}),
                    "per_class_json": json.dumps(per_class, ensure_ascii=False),
                    "confusion_matrix_json": json.dumps(cm.tolist()),
                    "Kmm_raw_directional_asymmetry": direction_asymmetry,
                    "Kmm_symmetry_error_after_average": symmetry_error,
                    "Kmm_diagonal_min": float(np.diag(Kmm).min()),
                    "Kmm_diagonal_max": float(np.diag(Kmm).max()),
                    "Kmm_eigenvalue_min": float(eigvals[0]),
                    "Kmm_eigenvalue_max": float(eigvals[-1]),
                    "Kmm_negative_eigenvalue_count": int(np.sum(eigvals < -threshold)),
                    "Kmm_retained_rank": int(retained.sum()),
                    "train_gram_symmetry_error": gram_symmetry_error,
                    "train_gram_eigenvalue_min": float(gram_eig[0]),
                    "train_gram_eigenvalue_max": float(gram_eig[-1]),
                    "train_gram_negative_eigenvalue_count": int(np.sum(gram_eig < -1e-8)),
                    "train_gram_effective_rank": effective_rank(Gtr),
                    "train_gram_similarity_to_ideal": similarity,
                    "train_64_approximation_relative_frobenius_error": approximation_error,
                    "runtime_sec": scenario_sec + shared_distribution_sec / len(LEVELS),
                    "feature_train_bytes": int(Ftr.nbytes),
                    "feature_validation_bytes": int(Fv.nbytes),
                    "feature_test_bytes": int(Fte.nbytes),
                    "readout_distribution_cache_bytes": int(
                        Dtr_f.nbytes + Dtr_r.nbytes + Dv_f.nbytes + Dv_r.nbytes +
                        Dte_f.nbytes + Dte_r.nbytes + Dmm_f.nbytes + Dmm_r.nbytes),
                }
                seed_rows.append(row)
                all_rows.append(row)
                details[str(p)] = {
                    "validation_C_candidates": val_candidates,
                    "selected_C": best["C"],
                    "noise_config": noise_cfg.to_dict(),
                    "landmark_eigenvalues": eigvals.tolist(),
                    "train_gram_eigenvalues": gram_eig.tolist(),
                    "Kmm": Kmm.tolist(),
                    "nystrom_transform": transform.tolist(),
                    "approximation_sample_train_row_indices": sample_ids.tolist(),
                    "per_class": per_class,
                    "confusion_matrix": cm.tolist(),
                }
                print(f"seed={seed} p={p:g} F1={row['macro_f1']:.4f} "
                      f"BalAcc={row['balanced_accuracy']:.4f} rank={row['train_gram_effective_rank']:.3f}",
                      flush=True)

            seed_dir = OUT / f"seed_{seed}"
            seed_dir.mkdir()
            pd.DataFrame(seed_rows).to_csv(seed_dir / "metrics.csv", index=False)
            (seed_dir / "details.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
            supports = {split: {name: int(np.sum(y == i)) for i, name in enumerate(names)}
                        for split, y in (("train", ytr), ("validation", yv), ("test", yte))}
            seed_manifests[str(seed)] = {
                "seed": seed,
                "source_archive": str(archive.relative_to(ROOT)),
                "source_archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
                "source_seed_manifest": source_manifest,
                "array_sha256": {k: sha256_array(z[k]) for k in
                                 ("Ztr", "ytr", "Zv", "yv", "Zte", "yte", "landmarks")},
                "landmark_count": len(landmarks),
                "split_sizes": {"train": len(ytr), "validation": len(yv), "test": len(yte)},
                "class_supports": supports,
                "shared_splits_and_landmarks_across_p": True,
                "shared_outcome_distribution_precompute_sec": shared_distribution_sec,
                "seed_wall_sec": time.perf_counter() - seed_started,
            }
            seed_summaries[str(seed)] = {"class_names": names, "details_path": f"seed_{seed}/details.json"}

    raw = pd.DataFrame(all_rows)
    raw.to_csv(OUT / "all_seed_metrics.csv", index=False)
    # Paired comparison against each seed's own p=0 reference.
    deltas = []
    metric_names = ["macro_f1", "balanced_accuracy", "accuracy"]
    for seed in SEEDS:
        seed_df = raw[raw.seed == seed].set_index("p_readout_error")
        ideal = seed_df.loc[0.0]
        for p in LEVELS:
            row = {"seed": seed, "p_readout_error": p}
            for metric in metric_names:
                row[f"{metric}_delta_vs_ideal"] = float(seed_df.loc[p, metric] - ideal[metric])
            deltas.append(row)
    paired = pd.DataFrame(deltas)
    paired.to_csv(OUT / "paired_deltas_vs_ideal.csv", index=False)

    aggregate_metrics = metric_names + [
        "train_gram_effective_rank", "train_gram_similarity_to_ideal",
        "train_64_approximation_relative_frobenius_error", "runtime_sec",
    ]
    summary_rows = []
    for p in LEVELS:
        group = raw[raw.p_readout_error == p]
        delta_group = paired[paired.p_readout_error == p]
        summary = {"p_readout_error": p, "n_seeds": len(group)}
        for metric in aggregate_metrics:
            vals = group[metric].astype(float)
            summary[f"{metric}_mean"] = float(vals.mean())
            summary[f"{metric}_sample_std"] = float(vals.std(ddof=1))
        for metric in ["macro_f1", "balanced_accuracy", "accuracy"]:
            vals = delta_group[f"{metric}_delta_vs_ideal"].astype(float)
            summary[f"{metric}_delta_vs_ideal_mean"] = float(vals.mean())
            summary[f"{metric}_delta_vs_ideal_sample_std"] = float(vals.std(ddof=1))
        summary_rows.append(summary)
    pd.DataFrame(summary_rows).to_csv(OUT / "mean_std_summary.csv", index=False)

    class_rows = []
    for p in LEVELS:
        group = raw[raw.p_readout_error == p]
        for name in seed_summaries["42"]["class_names"]:
            for metric in ("precision", "recall", "f1-score", "support"):
                values = [json.loads(row.per_class_json)[name][metric]
                          for row in group.itertuples()]
                class_rows.append({
                    "p_readout_error": p, "class": name, "metric": metric,
                    "mean": float(np.mean(values)),
                    "sample_std": float(np.std(values, ddof=1)),
                })
    pd.DataFrame(class_rows).to_csv(OUT / "class_metric_mean_std.csv", index=False)

    confusion_summary = {}
    for p in LEVELS:
        matrices = np.stack([np.asarray(json.loads(row.confusion_matrix_json), dtype=float)
                             for row in raw[raw.p_readout_error == p].itertuples()])
        confusion_summary[str(p)] = {
            "class_names": seed_summaries["42"]["class_names"],
            "mean_confusion_matrix": matrices.mean(axis=0).tolist(),
            "sample_std_confusion_matrix": matrices.std(axis=0, ddof=1).tolist(),
        }
    (OUT / "confusion_matrix_summary.json").write_text(
        json.dumps(confusion_summary, indent=2), encoding="utf-8")

    manifest = {
        "experiment": "E6 three-seed readout bit-flip utility validation",
        "config": "configs/academic_rare_class.yaml",
        "seeds": SEEDS,
        "split_sizes": {"train": 600, "validation": 1000, "test": 5000},
        "rank": 16,
        "readout_flip_levels_per_bit": LEVELS,
        "C_candidates": C_CANDIDATES,
        "selection": "validation Macro-F1 only; final test evaluated after C selection",
        "test_use": "final utility evaluation only; never used for C/model selection, landmarks, or transforms",
        "kernel_protocol": "symmetric directional average of analytic four-qubit overlap measurement distributions; per-seed fixed landmarks; Kmm eigenspectrum threshold max(1e-10,1e-8*lambda_max); retained positive spectrum whitened",
        "noise_scope": "independent symmetric measurement readout bit flips with probability p per measured bit; no gate noise and no real-device calibration claim",
        "results_by_seed": seed_manifests,
        "wall_sec": time.perf_counter() - wall_started,
        "peak_process_rss_bytes": int(rss_peak.peak),
        "memory_measurement": "psutil sampled process RSS every 50ms; readout cache bytes and feature-array bytes also logged per condition",
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (OUT / "REPORT.md").write_text(
        "# E6 readout bit-flip noise: three-seed validation\n\n"
        "See `all_seed_metrics.csv` for seed x noise-level test results, `paired_deltas_vs_ideal.csv` for paired differences, "
        "`mean_std_summary.csv` and `class_metric_mean_std.csv` for sample mean/standard deviation, and per-seed `details.json` "
        "for spectra, transforms, confusion matrices, and validation-only C selection. `manifest.json` records split/landmark hashes.\n\n"
        "The only simulated noise is an independent symmetric bit-flip on each measurement bit, with probability p, applied at readout. "
        "This is not gate error or calibrated hardware noise. E7-E9 were not run.\n",
        encoding="utf-8")
    print(f"E6 multi-seed results saved to {OUT}; wall={manifest['wall_sec']:.1f}s; "
          f"peak RSS={manifest['peak_process_rss_bytes']/1024/1024:.1f} MiB", flush=True)


if __name__ == "__main__":
    main()
