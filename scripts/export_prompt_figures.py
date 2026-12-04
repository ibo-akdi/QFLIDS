from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def read_csv(path: Path):
    try:
        return pd.read_csv(path) if path.exists() else None
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return None


def save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    return [f"{name}.png", f"{name}.pdf"]


def as_list(value):
    if isinstance(value, list):
        return value
    if not isinstance(value, str):
        return []
    try:
        result = json.loads(value)
    except json.JSONDecodeError:
        return []
    return result if isinstance(result, list) else []


def main():
    parser = argparse.ArgumentParser(description="Export held-out confusion and client fairness figures.")
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--output-dir", default="")
    args = parser.parse_args()
    root = Path(args.results_root).resolve()
    out = Path(args.output_dir).resolve() if args.output_dir else root / "figures_prompt"
    seeds = sorted(root.glob("full/seed_*"))
    manifest = {"results_root": str(root), "output_dir": str(out), "figures": []}

    matrices = []
    for seed_dir in seeds:
        raw = read_csv(seed_dir / "ablations" / "Full_Proposed" / "raw_results.csv")
        classes = read_csv(seed_dir / "class_distribution_test.csv")
        if raw is None or classes is None or raw.empty or "confusion_matrix" not in raw:
            continue
        try:
            matrix = np.asarray(json.loads(raw.iloc[0]["confusion_matrix"]), dtype=int)
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        names = classes.sort_values("class_id")["class_name"].astype(str).tolist()
        if matrix.ndim == 2 and matrix.shape == (len(names), len(names)):
            matrices.append((seed_dir.name.removeprefix("seed_"), matrix, names))

    if matrices:
        fig, axes = plt.subplots(1, len(matrices), figsize=(max(7, 5 * len(matrices)), 5), squeeze=False)
        for ax, (seed, matrix, names) in zip(axes[0], matrices):
            normalized = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
            sns.heatmap(normalized, vmin=0, vmax=1, cmap="Blues", ax=ax,
                        xticklabels=names, yticklabels=names,
                        annot=matrix if len(names) <= 9 else False, fmt="d")
            ax.set(title=f"Seed {seed}", xlabel="Predicted", ylabel="True")
            ax.tick_params(axis="x", rotation=45)
        manifest["figures"].append({"number": 14, "status": "generated",
                                    "files": save(fig, out, "fig14_confusion_matrices")})
    else:
        manifest["figures"].append({"number": 14, "status": "skipped",
                                    "reason": "held-out confusion matrices unavailable"})

    client_rows = []
    for seed_dir in seeds:
        metrics = read_csv(seed_dir / "ablations" / "Full_Proposed" / "round_metrics.csv")
        if metrics is None or metrics.empty or "client_f1s" not in metrics:
            continue
        scores = as_list(metrics.sort_values("round").iloc[-1]["client_f1s"])
        for index, score in enumerate(scores):
            try:
                client_rows.append({"seed": seed_dir.name.removeprefix("seed_"),
                                    "client": f"Client {index}", "macro_f1": float(score)})
            except (TypeError, ValueError):
                continue
    if client_rows:
        data = pd.DataFrame(client_rows)
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.stripplot(data=data, x="client", y="macro_f1", hue="seed", dodge=True, s=8, ax=ax)
        sns.pointplot(data=data, x="client", y="macro_f1", errorbar=None,
                      color="#bc4749", markers="D", ax=ax)
        ax.set(title="Client Macro-F1 at final validation round", xlabel="Client", ylabel="Macro-F1", ylim=(0, 1))
        ax.grid(axis="y", alpha=.25)
        manifest["figures"].append({"number": 15, "status": "generated",
                                    "files": save(fig, out, "fig15_client_fairness")})
    else:
        manifest["figures"].append({"number": 15, "status": "skipped",
                                    "reason": "per-client round metrics unavailable"})

    out.mkdir(parents=True, exist_ok=True)
    (out / "figure_14_15_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
