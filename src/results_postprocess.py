"""Post-process full-suite outputs for multiclass FPR and circuit counts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from .metrics import macro_fpr_from_confusion_matrix


def _correct_fpr(frame: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    required = {"task", "confusion_matrix", "fpr"}
    if not required.issubset(frame.columns):
        return frame, 0
    changed = 0
    for index, row in frame.iterrows():
        if str(row.get("task", "")).lower() != "multiclass":
            continue
        try:
            matrix = json.loads(row["confusion_matrix"])
            frame.at[index, "fpr"] = macro_fpr_from_confusion_matrix(matrix)
            changed += 1
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
    return frame, changed


def _save_corrected_csv(path: Path) -> Tuple[pd.DataFrame, int]:
    frame = pd.read_csv(path)
    frame, changed = _correct_fpr(frame)
    if changed:
        frame.to_csv(path, index=False)
    return frame, changed


def _confidence(values) -> Dict[str, float]:
    values = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy()
    n = len(values)
    mean = float(values.mean()) if n else float("nan")
    std = float(values.std(ddof=1)) if n > 1 else 0.0
    critical = float(student_t.ppf(0.975, n - 1)) if n > 1 else 0.0
    half = critical * std / np.sqrt(n) if n > 1 else 0.0
    return {"seed_count": n, "mean": mean, "std": std,
            "ci_low": mean - half, "ci_high": mean + half}


def finalize_full_results(results_dir: str | Path = "results") -> Dict[str, int]:
    """Correct derived multiclass FPR and append exact statevector run counts.

    The full-suite runner serializes confusion matrices for each seed, which
    lets this repair early runs whose metric implementation predated the
    macro one-vs-rest FPR fix. It also distinguishes pairwise kernel values
    from actual statevector circuit executions in scalability tables.
    """
    root = Path(results_dir).resolve()
    full_root = root / "full"
    corrected_rows = 0
    seed_fprs: Dict[Tuple[int, str], float] = {}
    circuit_counts: Dict[Tuple[int, int], int] = {}

    for seed_dir in sorted(full_root.glob("seed_*")):
        try:
            seed = int(seed_dir.name.split("_", 1)[1])
        except ValueError:
            continue
        for csv_path in seed_dir.rglob("*.csv"):
            try:
                frame, changed = _save_corrected_csv(csv_path)
            except (pd.errors.EmptyDataError, OSError, ValueError):
                continue
            corrected_rows += changed
            if csv_path.name == "e1_raw_results.csv" and {
                "model_name", "fpr"
            }.issubset(frame.columns):
                for _, row in frame.iterrows():
                    seed_fprs[(seed, str(row["model_name"]))] = float(row["fpr"])

        seed_baselines = seed_dir / "baselines"
        for table_name in ["table_model_comparison.csv", "raw_results.csv"]:
            table_path = seed_baselines / table_name
            if not table_path.exists():
                continue
            frame = pd.read_csv(table_path)
            if {"Model", "FPR"}.issubset(frame.columns):
                for index, row in frame.iterrows():
                    key = (seed, str(row["Model"]))
                    if key in seed_fprs:
                        frame.at[index, "FPR"] = seed_fprs[key]
                frame.to_csv(table_path, index=False)

        stats_path = seed_dir / "dataset_stats.json"
        n_test = 100
        if stats_path.exists():
            try:
                stats = json.loads(stats_path.read_text(encoding="utf-8"))
                n_test = int(stats.get(
                    "test", {}
                ).get("n_samples", stats.get("n_test", stats.get("n_test_quantum", n_test))))
            except (ValueError, TypeError, OSError):
                pass
        for table_name in ["scalability_results.csv", "raw_results.csv"]:
            table_path = seed_dir / "scalability" / table_name
            if not table_path.exists():
                continue
            frame = pd.read_csv(table_path)
            if "n_samples" not in frame:
                continue
            frame["n_circuit_executions"] = 2 * frame["n_samples"].astype(int) + n_test
            frame.to_csv(table_path, index=False)
            for _, row in frame.iterrows():
                circuit_counts[(seed, int(row["n_samples"]))] = int(
                    row["n_circuit_executions"]
                )

    # Refresh aggregate baseline tables from corrected per-seed metrics.
    baseline_root = root / "baselines"
    for table_name in ["table_model_comparison.csv", "raw_results.csv"]:
        table_path = baseline_root / table_name
        if not table_path.exists():
            continue
        frame = pd.read_csv(table_path)
        if {"Model", "FPR"}.issubset(frame.columns):
            for index, row in frame.iterrows():
                seed_value = row.get("seed")
                if pd.notna(seed_value):
                    value = seed_fprs.get((int(seed_value), str(row["Model"])))
                    if value is not None:
                        frame.at[index, "FPR"] = value
            frame.to_csv(table_path, index=False)

    summary_path = baseline_root / "summary_results.csv"
    raw_path = baseline_root / "raw_results.csv"
    if summary_path.exists() and raw_path.exists():
        summary = pd.read_csv(summary_path)
        raw = pd.read_csv(raw_path)
        if {"metric", "Model", "mean", "std", "ci_low", "ci_high"}.issubset(summary.columns):
            for index, row in summary.iterrows():
                if str(row["metric"]).lower() != "fpr":
                    continue
                values = raw.loc[raw["Model"] == row["Model"], "FPR"]
                for key, value in _confidence(values).items():
                    summary.at[index, key] = value
            summary.to_csv(summary_path, index=False)

    complete_path = baseline_root / "table_complete_model_comparison.csv"
    if complete_path.exists():
        complete = pd.read_csv(complete_path)
        if {"model", "family", "seed", "fpr"}.issubset(complete.columns):
            for index, row in complete.iterrows():
                if row["family"] != "centralized" or pd.isna(row["seed"]):
                    continue
                value = seed_fprs.get((int(row["seed"]), str(row["model"])))
                if value is not None:
                    complete.at[index, "fpr"] = value
            complete.to_csv(complete_path, index=False)
        complete_summary_path = baseline_root / "table_complete_model_summary.csv"
        if complete_summary_path.exists():
            summary = pd.read_csv(complete_summary_path)
            if {"model", "metric"}.issubset(summary.columns):
                for index, row in summary.iterrows():
                    if str(row["metric"]).lower() != "fpr":
                        continue
                    values = complete.loc[complete["model"] == row["model"], "fpr"]
                    for key, value in _confidence(values).items():
                        summary.at[index, key] = value
                summary.to_csv(complete_summary_path, index=False)

    scalability_root = root / "scalability"
    for table_name in ["scalability_results.csv", "raw_results.csv"]:
        table_path = scalability_root / table_name
        if not table_path.exists():
            continue
        frame = pd.read_csv(table_path)
        if {"seed", "n_samples"}.issubset(frame.columns):
            frame["n_circuit_executions"] = [
                circuit_counts.get((int(row.seed), int(row.n_samples)), np.nan)
                for row in frame.itertuples()
            ]
            frame.to_csv(table_path, index=False)

    # Add CI rows for the newly recorded circuit-execution metric.
    scalability_summary = scalability_root / "summary_results.csv"
    scalability_raw = scalability_root / "raw_results.csv"
    if scalability_summary.exists() and scalability_raw.exists():
        summary = pd.read_csv(scalability_summary)
        raw = pd.read_csv(scalability_raw)
        if {"n_samples", "n_circuit_executions"}.issubset(raw.columns):
            summary = summary[
                summary.get("metric", pd.Series(dtype=str)) != "n_circuit_executions"
            ]
            rows = []
            for n_samples, group in raw.groupby("n_samples"):
                rows.append({"n_samples": n_samples, "metric": "n_circuit_executions",
                             **_confidence(group["n_circuit_executions"])})
            summary = pd.concat([summary, pd.DataFrame(rows)], ignore_index=True, sort=False)
            summary.to_csv(scalability_summary, index=False)

    return {"multiclass_fpr_rows_corrected": corrected_rows,
            "scalability_seed_sample_counts": len(circuit_counts)}


if __name__ == "__main__":
    print(finalize_full_results())
