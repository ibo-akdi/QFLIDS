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


def read_csv(path: Path) -> pd.DataFrame | None:
    try:
        return pd.read_csv(path) if path.is_file() else None
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
        return None


def save(fig, out: Path, name: str) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    return [f"{name}.png", f"{name}.pdf"]


def json_list(value):
    try:
        result = json.loads(value) if isinstance(value, str) else value
        return result if isinstance(result, list) else []
    except (TypeError, ValueError, json.JSONDecodeError):
        return []


def main() -> None:
    parser = argparse.ArgumentParser(description="Export full-suite tables and prompt figure matrix.")
    parser.add_argument("--results-root", required=True, help="Full-suite output directory")
    args = parser.parse_args()
    root = Path(args.results_root).resolve()
    table_dir, fig_dir = root / "tables", root / "figures_prompt"
    table_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    seeds = sorted(root.glob("full/seed_*"), key=lambda p: int(p.name.split("_")[-1]))

    table_sources = {
        "table_model_comparison.csv": root / "baselines/raw_results.csv",
        "table_non_iid_results.csv": root / "non_iid/raw_results.csv",
        "table_noise_results.csv": root / "nisq/table_noise_results.csv",
        "table_privacy_results.csv": root / "privacy/privacy_tradeoff.csv",
        "table_ablation_results.csv": root / "ablations/ablation_results.csv",
        "table_communication_results.csv": root / "communication_results.csv",
        "table_scalability_results.csv": root / "scalability/scalability_results.csv",
    }
    table_status = {}
    for name, source in table_sources.items():
        frame = read_csv(source)
        if frame is not None:
            frame.to_csv(table_dir / name, index=False)
            table_status[name] = {"status": "generated", "rows": len(frame)}
        else:
            table_status[name] = {"status": "skipped", "reason": f"missing {source}"}

    fed_frames, raw_frames, round_frames = [], [], []
    for seed_dir in seeds:
        raw = read_csv(seed_dir / "ablations/Full_Proposed/raw_results.csv")
        rounds = read_csv(seed_dir / "ablations/Full_Proposed/round_metrics.csv")
        if raw is not None and not raw.empty:
            fed_frames.append(raw)
        if rounds is not None and not rounds.empty:
            rounds["seed"] = seed_dir.name.removeprefix("seed_")
            round_frames.append(rounds)
        class_path = seed_dir / "class_distribution_test.csv"
        class_frame = read_csv(class_path)
        if class_frame is not None:
            raw_frames.append(class_frame)
    if fed_frames:
        fed = pd.concat(fed_frames, ignore_index=True, sort=False)
        fed.to_csv(table_dir / "table_federated_results.csv", index=False)
        table_status["table_federated_results.csv"] = {"status": "generated", "rows": len(fed)}
    else:
        fed = pd.DataFrame()
        table_status["table_federated_results.csv"] = {"status": "skipped", "reason": "no Full_Proposed rows"}

    # Prefer the current-protocol reproducible sweep. The legacy path below is
    # retained only for older bundles that predate this sweep script.
    scale = read_csv(root / "client_scalability_multiseed/raw_results.csv")
    if scale is None:
        scale = read_csv(root / "client_scalability_multiseed/table_client_scalability_results.csv")
    if scale is not None:
        scale.to_csv(table_dir / "table_client_scalability_results.csv", index=False)
        table_status["table_client_scalability_results.csv"] = {"status": "generated", "rows": len(scale)}
    else:
        table_status["table_client_scalability_results.csv"] = {"status": "skipped", "reason": "client-count sweep not found"}

    generated = {}
    # Figures 1-3, 6, 8-9, 12, and 16 are produced by the full-suite runner.
    runner_figs = root / "figures"
    for number in (1, 2, 3, 6, 8, 9, 12, 16):
        matches = sorted(runner_figs.glob(f"fig{number:02d}_*.png"))
        source_files = []
        for path in matches:
            source_files.append(str(path.relative_to(root)))
            pdf_path = path.with_suffix(".pdf")
            if pdf_path.is_file():
                source_files.append(str(pdf_path.relative_to(root)))
        generated[str(number)] = {
            "status": "generated" if matches else "skipped",
            "files": source_files,
            **({} if matches else {"reason": "full-suite source figure not found"}),
        }

    # Figures 4, 5, and 11: round-level convergence, fairness, and communication.
    if round_frames:
        fig, ax = plt.subplots(figsize=(8, 5))
        for frame in round_frames:
            ax.plot(frame["round"], frame["global_val_macro_f1"], marker="o", label=f"Seed {frame['seed'].iloc[0]}")
        ax.set(xlabel="Federated round", ylabel="Validation Macro-F1", title="Global validation Macro-F1 by round", ylim=(0, 1))
        ax.grid(alpha=.25); ax.legend(frameon=False)
        generated["4"] = {"status": "generated", "files": save(fig, fig_dir, "fig04_global_f1_round")}

        fig, ax = plt.subplots(figsize=(8, 5))
        for frame in round_frames:
            seed = frame["seed"].iloc[0]
            ax.plot(frame["round"], frame["worst_client_f1"], marker="o", label=f"Worst, seed {seed}")
            ax.plot(frame["round"], frame["best_client_f1"], marker="x", linestyle="--", alpha=.7, label=f"Best, seed {seed}")
        ax.set(xlabel="Federated round", ylabel="Client Macro-F1", title="Worst/best client Macro-F1 by round", ylim=(0, 1))
        ax.grid(alpha=.25); ax.legend(frameon=False, ncol=2, fontsize=8)
        generated["5"] = {"status": "generated", "files": save(fig, fig_dir, "fig05_worst_client_f1")}

        fig, ax = plt.subplots(figsize=(8, 5))
        for frame in round_frames:
            comm = (frame["cumulative_upload_bytes"] + frame["cumulative_download_bytes"]) / 1024
            ax.plot(comm, frame["global_val_macro_f1"], marker="o", label=f"Seed {frame['seed'].iloc[0]}")
        ax.set(xlabel="Cumulative communication (KB)", ylabel="Validation Macro-F1", title="Communication cost vs performance", ylim=(0, 1))
        ax.grid(alpha=.25); ax.legend(frameon=False)
        generated["11"] = {"status": "generated", "files": save(fig, fig_dir, "fig11_communication_performance")}
    else:
        for number in (4, 5, 11):
            generated[str(number)] = {"status": "skipped", "reason": "round_metrics.csv not found"}

    # Figure 7: class-wise recall with descriptive across-seed standard deviations.
    recall_cols = [c for c in fed.columns if c.startswith("per_class_recall_")]
    if recall_cols:
        values = fed[recall_cols].apply(pd.to_numeric, errors="coerce")
        means, stds = values.mean(), values.std(ddof=1).fillna(0)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar([c.removeprefix("per_class_recall_") for c in recall_cols], means,
               yerr=stds, color="#287271", capsize=3)
        ax.set(ylabel="Recall", title="Per-class recall across configured seeds", ylim=(0, 1))
        ax.tick_params(axis="x", rotation=30); ax.grid(axis="y", alpha=.25)
        generated["7"] = {"status": "generated", "files": save(fig, fig_dir, "fig07_rare_class_recall")}
    else:
        generated["7"] = {"status": "skipped", "reason": "per-class recall columns unavailable"}

    # Figure 10: kernel fidelity similarity under the noise sweep.
    noise = read_csv(root / "nisq/table_noise_results.csv")
    if noise is not None and "kernel_similarity" in noise and "scenario" in noise:
        scenario_order = noise["scenario"].drop_duplicates().astype(str).tolist()
        stats = (noise.groupby("scenario")["kernel_similarity"]
                 .agg(["mean", "std"]).reindex(scenario_order).reset_index())
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(stats["scenario"], stats["mean"], yerr=stats["std"].fillna(0),
               color="#BC4749", capsize=3)
        ax.set(ylabel="Kernel similarity to clean", title="Quantum-kernel fidelity vs noise", ylim=(0, 1.05))
        def noise_label(value: str) -> str:
            if value == "clean":
                return "Clean"
            if value.startswith("depolarizing_phase_"):
                return "Depol. + phase\n" + value.removeprefix("depolarizing_phase_")
            if value.startswith("amplitude_damping_"):
                return "Amplitude\n" + value.removeprefix("amplitude_damping_")
            if value.startswith("readout_error_"):
                return "Readout error\n" + value.removeprefix("readout_error_")
            if value.startswith("finite_shots_"):
                return "Finite shots\n" + value.removeprefix("finite_shots_")
            return value.replace("_", " ").title()
        ax.set_xticks(range(len(stats)))
        ax.set_xticklabels([noise_label(str(value)) for value in stats["scenario"]], fontsize=8)
        ax.grid(axis="y", alpha=.25)
        generated["10"] = {"status": "generated", "files": save(fig, fig_dir, "fig10_noise_kernel_fidelity")}
    else:
        generated["10"] = {"status": "skipped", "reason": "kernel_similarity noise metric unavailable"}

    # Figure 13: 3/5/10-client utility and serialized communication.
    if scale is not None and not scale.empty:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
        sns.lineplot(data=scale, x="n_clients", y="global_macro_f1", hue="seed", marker="o", ax=axes[0])
        axes[0].set(title="Client-count utility", xlabel="Number of clients", ylabel="Macro-F1", ylim=(0, 1))
        comm = (scale.groupby("n_clients")["total_comm_bytes"]
                .agg(["mean", "std"]).reset_index())
        axes[1].errorbar(
            comm["n_clients"], comm["mean"], yerr=comm["std"].fillna(0),
            marker="o", color="#3D405B", capsize=3,
        )
        axes[1].set(title="Mean serialized communication", xlabel="Number of clients", ylabel="Bytes per run")
        for ax in axes: ax.grid(alpha=.25)
        generated["13"] = {"status": "generated", "files": save(fig, fig_dir, "fig13_client_count_scalability")}
    else:
        generated["13"] = {"status": "skipped", "reason": "client-count scalability table unavailable"}

    # Figure 14: held-out confusion matrices, one panel per seed.
    matrices = []
    for seed_dir in seeds:
        raw = read_csv(seed_dir / "ablations/Full_Proposed/raw_results.csv")
        classes = read_csv(seed_dir / "class_distribution_test.csv")
        if raw is None or classes is None or raw.empty or "confusion_matrix" not in raw:
            continue
        try:
            matrix = np.asarray(json.loads(raw.iloc[0]["confusion_matrix"]), dtype=int)
        except (TypeError, ValueError, json.JSONDecodeError):
            continue
        names = classes.sort_values("class_id")["class_name"].astype(str).tolist()
        if matrix.shape == (len(names), len(names)):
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
        generated["14"] = {"status": "generated", "files": save(fig, fig_dir, "fig14_confusion_matrices")}
    else:
        generated["14"] = {"status": "skipped", "reason": "held-out confusion matrices unavailable"}

    # Figure 15: per-client fairness at the last validation round.
    fairness = []
    for frame in round_frames:
        if "client_f1s" not in frame:
            continue
        scores = json_list(frame.sort_values("round").iloc[-1]["client_f1s"])
        fairness.extend({"seed": frame["seed"].iloc[0], "client": f"Client {i}", "f1": float(score)}
                        for i, score in enumerate(scores))
    if fairness:
        data = pd.DataFrame(fairness)
        fig, ax = plt.subplots(figsize=(8, 5))
        sns.stripplot(data=data, x="client", y="f1", hue="seed", dodge=True, s=8, ax=ax)
        ax.set(title="Client Macro-F1 at final validation round", xlabel="Client", ylabel="Macro-F1", ylim=(0, 1))
        ax.grid(axis="y", alpha=.25)
        generated["15"] = {"status": "generated", "files": save(fig, fig_dir, "fig15_client_fairness")}
    else:
        generated["15"] = {"status": "skipped", "reason": "client round metrics unavailable"}

    manifest = {
        "results_root": str(root), "tables_dir": str(table_dir), "figures_dir": str(fig_dir),
        "seeds": [p.name.removeprefix("seed_") for p in seeds],
        "tables": table_status,
        "figures": generated,
        "descriptive_warning": "Three-seed confidence intervals are descriptive; tiny per-class support remains unstable.",
    }
    encoded_manifest = json.dumps(manifest, indent=2)
    (table_dir / "export_manifest.json").write_text(encoded_manifest, encoding="utf-8")
    (fig_dir / "figure_manifest.json").write_text(encoded_manifest, encoding="utf-8")
    print(encoded_manifest)


if __name__ == "__main__":
    main()
