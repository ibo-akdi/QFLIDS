"""Build locale-independent summary, paired and class-level CSVs for matched runs."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def postprocess(root: Path) -> None:
    rows = []
    class_rows = []
    for seed_dir in sorted(root.glob("seed_*")):
        if not seed_dir.is_dir():
            continue
        seed_result_path = seed_dir / "seed_result.json"
        if not seed_result_path.is_file():
            continue
        seed_result = json.loads(seed_result_path.read_text(encoding="utf-8-sig"))
        if seed_result.get("status") != "completed":
            continue
        if seed_result.get("federated_best_validation_round") is None:
            raise ValueError(f"Missing validation-selected round: {seed_result_path}")
        central = json.loads((seed_dir / "central_matched.json").read_text(encoding="utf-8-sig"))
        fed = json.loads((seed_dir / "federated_fedavg" / "test_metrics.json").read_text(
            encoding="utf-8-sig"
        ))
        row = {
            "seed": int(seed_result["seed"]),
            "central_accuracy": float(central["accuracy"]),
            "central_balanced_accuracy": float(central["balanced_accuracy"]),
            "central_macro_f1": float(central["macro_f1"]),
            "federated_accuracy": float(fed["accuracy"]),
            "federated_balanced_accuracy": float(fed["balanced_accuracy"]),
            "federated_macro_f1": float(fed["macro_f1"]),
            "federated_best_validation_round": int(
                seed_result["federated_best_validation_round"]
            ),
            "nystrom_rank": int(seed_result["nystrom_rank"]),
            "landmark_sha256": seed_result["landmark_sha256"],
            "nystrom_transform_sha256": seed_result["nystrom_transform_sha256"],
            "runtime_sec": float(seed_result["federated_runtime_sec"]),
        }
        rows.append(row)
        central_report = central["classification_report"]
        for class_name, metrics in central_report.items():
            if class_name in {"accuracy", "macro avg", "weighted avg"}:
                continue
            key = class_name.lower()
            class_rows.append({
                "seed": row["seed"], "class": class_name,
                "model": "central_matched_objective",
                "precision": float(metrics["precision"]),
                "recall": float(metrics["recall"]),
                "f1": float(metrics["f1-score"]),
                "support": int(metrics["support"]),
            })
            class_rows.append({
                "seed": row["seed"], "class": class_name,
                "model": "federated_fedavg",
                "precision": float(fed[f"per_class_precision_{key}"]),
                "recall": float(fed[f"per_class_recall_{key}"]),
                "f1": float(fed[f"per_class_f1_{key}"]),
                "support": int(fed[f"per_class_support_{key}"]),
            })
    if not rows:
        raise ValueError(f"No validation-selected completed seeds found in {root}")

    with (root / "raw_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)

    summary = []
    for model in ("central", "federated"):
        item = {"model": model, "n_seeds": len(rows)}
        for metric in ("accuracy", "balanced_accuracy", "macro_f1"):
            values = [row[f"{model}_{metric}"] for row in rows]
            mean = sum(values) / len(values)
            sd = ((sum((value - mean) ** 2 for value in values) / (len(values) - 1)) ** 0.5
                  if len(values) > 1 else "")
            item[f"{metric}_mean"] = mean
            item[f"{metric}_sample_sd"] = sd
        summary.append(item)
    with (root / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader(); writer.writerows(summary)

    paired = [{
        "seed": row["seed"],
        "comparison": "federated_fedavg - central_matched_objective",
        "accuracy_difference": row["federated_accuracy"] - row["central_accuracy"],
        "balanced_accuracy_difference": (
            row["federated_balanced_accuracy"] - row["central_balanced_accuracy"]
        ),
        "macro_f1_difference": row["federated_macro_f1"] - row["central_macro_f1"],
    } for row in rows]
    with (root / "paired_differences.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(paired[0]))
        writer.writeheader(); writer.writerows(paired)
    with (root / "class_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(class_rows[0]))
        writer.writeheader(); writer.writerows(class_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", required=True)
    args = parser.parse_args()
    postprocess(Path(args.results_dir).resolve())


if __name__ == "__main__":
    main()
