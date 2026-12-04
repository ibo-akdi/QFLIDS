"""
=============================================================================
src/visualization.py — Figure Generation for Academic Paper
=============================================================================
Project: Privacy-Preserving IIoT IDS via Federated Quantum Kernel SVM

Generates all figures needed for the paper:
  1.  Class distribution
  2.  Client class distribution (non-IID)
  3.  Dirichlet visualization
  4.  Global F1 vs federated round
  5.  Worst-client F1 vs round
  6.  Model comparison bar chart
  7.  Rare-class recall comparison
  8.  Privacy epsilon vs F1
  9.  Noise level vs F1
  10. Noise level vs kernel fidelity (KTA)
  11. Communication vs performance
  12. Sample size vs runtime
  13. Number of clients vs performance
  14. Confusion matrix heatmap
  15. Client fairness plot
  16. Ablation comparison

All figures saved as PNG (300 DPI) and PDF.
=============================================================================
"""
from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.gridspec import GridSpec

from .logger import get_logger

log = get_logger()

# Publication-quality style
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

PALETTE = sns.color_palette("husl", 10)
ACCENT = "#2196F3"


def _save_fig(fig: plt.Figure, name: str, figures_dir: str) -> str:
    """Save figure as PNG and PDF."""
    os.makedirs(figures_dir, exist_ok=True)
    png_path = os.path.join(figures_dir, f"{name}.png")
    pdf_path = os.path.join(figures_dir, f"{name}.pdf")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    log.info(f"  Figure saved: {png_path}")
    return png_path


# -----------------------------------------------------------------------------
# Fig 1: Class Distribution
# -----------------------------------------------------------------------------

def plot_class_distribution(
    y: np.ndarray,
    class_names: List[str],
    title: str = "Class Distribution",
    figures_dir: str = "results/figures",
    name: str = "fig01_class_distribution",
) -> str:
    counts = [(class_names[i] if i < len(class_names) else str(i),
               int((y == i).sum()))
              for i in np.unique(y)]
    counts.sort(key=lambda x: -x[1])
    labels, values = zip(*counts)

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.8), 5))
    colors = PALETTE[:len(labels)]
    bars = ax.bar(labels, values, color=colors, edgecolor="white", linewidth=0.5)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val:,}", ha="center", va="bottom", fontsize=9)

    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Class")
    ax.set_ylabel("Count")
    ax.set_yscale("log")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    return _save_fig(fig, name, figures_dir)


# -----------------------------------------------------------------------------
# Fig 2: Client Class Distribution
# -----------------------------------------------------------------------------

def plot_client_distribution(
    client_datasets: List[Tuple[np.ndarray, np.ndarray]],
    class_names: List[str],
    alpha: float,
    figures_dir: str = "results/figures",
    name: str = "fig02_client_distribution",
) -> str:
    n_clients = len(client_datasets)
    n_classes = len(class_names)
    data = np.zeros((n_clients, n_classes))

    for k, (_, y_k) in enumerate(client_datasets):
        for i in range(n_classes):
            data[k, i] = int((y_k == i).sum())
    # Normalize per client
    row_sums = data.sum(axis=1, keepdims=True)
    data_norm = np.divide(data, row_sums, where=row_sums > 0)

    fig, ax = plt.subplots(figsize=(10, max(4, n_clients * 0.6)))
    bottom = np.zeros(n_clients)
    colors = PALETTE[:n_classes]

    for i, cls in enumerate(class_names):
        ax.barh(range(n_clients), data_norm[:, i], left=bottom,
                color=colors[i], label=cls, edgecolor="white", linewidth=0.3)
        bottom += data_norm[:, i]

    ax.set_xlabel("Fraction of samples")
    ax.set_ylabel("Client")
    ax.set_yticks(range(n_clients))
    ax.set_yticklabels([f"Client {k}" for k in range(n_clients)])
    ax.set_xlim(0, 1)
    ax.set_title(f"Client Data Distribution (α={alpha})", fontweight="bold")
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1), ncol=1)
    plt.tight_layout()
    return _save_fig(fig, name, figures_dir)


# -----------------------------------------------------------------------------
# Fig 3: Dirichlet visualization
# -----------------------------------------------------------------------------

def plot_dirichlet_visualization(
    alpha_values: List[float],
    n_clients: int = 3,
    n_classes: int = 2,
    figures_dir: str = "results/figures",
    name: str = "fig03_dirichlet_visualization",
) -> str:
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(1, len(alpha_values),
                              figsize=(4 * len(alpha_values), 4))
    if len(alpha_values) == 1:
        axes = [axes]

    for ax, alpha in zip(axes, alpha_values):
        data = np.zeros((n_clients, n_classes))
        for c in range(n_classes):
            props = rng.dirichlet(np.ones(n_clients) * alpha)
            data[:, c] = props

        bottom = np.zeros(n_clients)
        for c in range(n_classes):
            ax.bar(range(n_clients), data[:, c], bottom=bottom,
                   color=PALETTE[c], label=f"Class {c}", edgecolor="white")
            bottom += data[:, c]

        ax.set_title(f"α={alpha}\n({'IID' if alpha >= 10 else 'non-IID'})")
        ax.set_xlabel("Client")
        ax.set_ylabel("Fraction")
        ax.set_xticks(range(n_clients))

    axes[0].legend(loc="upper right")
    plt.suptitle("Dirichlet Non-IID Data Distribution", fontweight="bold")
    plt.tight_layout()
    return _save_fig(fig, name, figures_dir)


# -----------------------------------------------------------------------------
# Fig 4&5: Federated round convergence
# -----------------------------------------------------------------------------

def plot_federated_convergence(
    round_metrics: List[Dict],
    figures_dir: str = "results/figures",
    name: str = "fig04_federated_convergence",
) -> str:
    rounds = [m["round"] for m in round_metrics]
    global_f1 = [m.get("global_val_macro_f1", m.get("global_train_macro_f1", 0))
                 for m in round_metrics]
    worst_f1 = [m.get("worst_client_f1", 0) for m in round_metrics]
    best_f1 = [m.get("best_client_f1", 0) for m in round_metrics]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)

    # Global F1
    ax1.plot(rounds, global_f1, "o-", color=ACCENT, linewidth=2.5,
             markersize=8, label="Global Macro-F1")
    ax1.fill_between(rounds, worst_f1, best_f1, alpha=0.15, color=ACCENT,
                      label="Client F1 range")
    ax1.set_ylabel("Macro-F1 Score")
    ax1.set_title("Global F1 vs Federated Round", fontweight="bold")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0, 1.05)

    # Worst-client F1
    ax2.plot(rounds, worst_f1, "s--", color="#F44336", linewidth=2,
             markersize=7, label="Worst-client Macro-F1")
    ax2.plot(rounds, best_f1, "^--", color="#4CAF50", linewidth=2,
             markersize=7, label="Best-client Macro-F1")
    fairness = [b - w for b, w in zip(best_f1, worst_f1)]
    ax2r = ax2.twinx()
    ax2r.fill_between(rounds, fairness, alpha=0.1, color="#FF9800")
    ax2r.plot(rounds, fairness, color="#FF9800", linewidth=1.5,
               linestyle=":", label="Fairness Gap")
    ax2r.set_ylabel("Fairness Gap", color="#FF9800")
    ax2.set_xlabel("Federated Round")
    ax2.set_ylabel("Macro-F1 Score")
    ax2.set_title("Client Fairness vs Round", fontweight="bold")
    ax2.legend(loc="lower left")
    ax2r.legend(loc="lower right")
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1.05)
    ax2.set_xticks(rounds)

    plt.tight_layout()
    return _save_fig(fig, name, figures_dir)


# -----------------------------------------------------------------------------
# Fig 6: Model comparison bar chart
# -----------------------------------------------------------------------------

def plot_model_comparison(
    comparison_df: pd.DataFrame,
    metrics: Optional[List[str]] = None,
    figures_dir: str = "results/figures",
    name: str = "fig06_model_comparison",
) -> str:
    metrics = metrics or ["Macro_F1", "Attack_Recall", "Benign_Recall", "FPR", "AUC_ROC"]
    if "seed" in comparison_df.columns and "Model" in comparison_df.columns:
        numeric_metrics = [m for m in metrics if m in comparison_df.columns]
        comparison_df = comparison_df.groupby("Model", as_index=False)[numeric_metrics].mean()
    models = comparison_df["Model"].tolist()
    n_models = len(models)
    n_metrics = len(metrics)

    fig, ax = plt.subplots(figsize=(max(10, n_models * 1.2), 6))
    x = np.arange(n_metrics)
    width = 0.8 / n_models
    colors = PALETTE[:n_models]

    for i, (model, color) in enumerate(zip(models, colors)):
        row = comparison_df[comparison_df["Model"] == model].iloc[0]
        vals = [float(row.get(m, 0)) for m in metrics]
        offset = (i - n_models / 2 + 0.5) * width
        bars = ax.bar(x + offset, vals, width, label=model,
                      color=color, edgecolor="white", linewidth=0.5, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", "\n") for m in metrics], fontsize=10)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.1)
    ax.set_title("Model Comparison — IDS Performance", fontweight="bold")
    ax.legend(loc="upper right", ncol=2)
    ax.axhline(y=0.9, color="gray", linestyle="--", alpha=0.5, linewidth=1)
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    return _save_fig(fig, name, figures_dir)


# -----------------------------------------------------------------------------
# Fig 8: Privacy epsilon vs F1
# -----------------------------------------------------------------------------

def plot_privacy_tradeoff(
    privacy_df: pd.DataFrame,
    figures_dir: str = "results/figures",
    name: str = "fig08_privacy_tradeoff",
) -> str:
    fig, ax = plt.subplots(figsize=(8, 5))

    df = privacy_df.copy()
    if "seed" in df.columns:
        value_columns = [c for c in ["global_macro_f1", "worst_client_f1", "fairness_gap"]
                         if c in df.columns]
        identity = [c for c in ["epsilon", "privacy_mode"] if c in df.columns]
        df = df.groupby(identity, as_index=False)[value_columns].mean()
    # Replace inf with large number for plot
    df["epsilon_plot"] = df["epsilon"].replace(float("inf"), 10.0)
    df_sorted = df.sort_values("epsilon_plot")

    ax.plot(df_sorted["epsilon_plot"], df_sorted["global_macro_f1"],
            "o-", color=ACCENT, linewidth=2.5, markersize=8, label="Macro-F1")

    # Mark the no-DP point
    no_dp = df[df["epsilon"] == float("inf")]
    if not no_dp.empty:
        ax.axhline(y=no_dp["global_macro_f1"].values[0],
                   color="gray", linestyle="--", alpha=0.7, label="No DP (ε=∞)")

    ax.set_xlabel("Privacy Budget ε (lower = more private)")
    ax.set_ylabel("Global Macro-F1")
    ax.set_title("Privacy-Utility Trade-off", fontweight="bold")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return _save_fig(fig, name, figures_dir)


# -----------------------------------------------------------------------------
# Fig 9&10: Noise level vs F1 and KTA
# -----------------------------------------------------------------------------

def plot_noise_analysis(
    noise_df: pd.DataFrame,
    figures_dir: str = "results/figures",
    name: str = "fig09_noise_analysis",
) -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    if "scenario" in noise_df.columns:
        metrics = [c for c in ["macro_f1", "kernel_target_alignment"]
                   if c in noise_df.columns]
        plot_df = noise_df.groupby("scenario", as_index=False)[metrics].mean()
        x = np.arange(len(plot_df))
        f1 = plot_df["macro_f1"].to_numpy()
        kta = plot_df["kernel_target_alignment"].to_numpy() if "kernel_target_alignment" in plot_df else None
        labels = plot_df["scenario"].tolist()
        ax1.plot(x, f1, "o-", color=ACCENT, linewidth=2.5, markersize=7)
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=55, ha="right", fontsize=8)
        ax1.set_xlabel("Noise scenario")
    else:
        noise = noise_df["noise_level"]
        f1 = noise_df["macro_f1"]
        kta = noise_df["kernel_target_alignment"] if "kernel_target_alignment" in noise_df else None
        ax1.plot(noise, f1, "o-", color=ACCENT, linewidth=2.5, markersize=8)
        ax1.fill_between(noise, f1 * 0.95, f1 * 1.05, alpha=0.1, color=ACCENT)
        ax1.set_xlabel("Depolarizing Noise p")
    ax1.set_ylabel("Macro-F1")
    ax1.set_title("Classification by Noise Scenario", fontweight="bold")
    if "scenario" not in noise_df.columns:
        ax1.axvline(x=0.01, color="gray", linestyle="--", alpha=0.6, label="Typical NISQ")
        ax1.legend()
    ax1.grid(True, alpha=0.3)

    # KTA vs noise
    if kta is not None:
        x_values = x if "scenario" in noise_df.columns else noise
        ax2.plot(x_values, kta, "s-", color="#F44336", linewidth=2.5, markersize=7)
        if "scenario" in noise_df.columns:
            ax2.set_xticks(x_values)
            ax2.set_xticklabels(labels, rotation=55, ha="right", fontsize=8)
            ax2.set_xlabel("Noise scenario")
        else:
            ax2.set_xlabel("Depolarizing Noise p")
        ax2.set_ylabel("Kernel-Target Alignment (KTA)")
        ax2.set_title("KTA vs Quantum Noise Level", fontweight="bold")
        ax2.grid(True, alpha=0.3)
    else:
        ax2.text(0.5, 0.5, "KTA data not available",
                 ha="center", va="center", transform=ax2.transAxes)

    plt.tight_layout()
    return _save_fig(fig, name, figures_dir)


# -----------------------------------------------------------------------------
# Fig 12: Scalability (sample size vs runtime)
# -----------------------------------------------------------------------------

def plot_scalability(
    scalability_df: pd.DataFrame,
    figures_dir: str = "results/figures",
    name: str = "fig12_scalability",
) -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    if "seed" in scalability_df.columns:
        scalability_df = scalability_df.groupby("n_samples", as_index=False)[
            ["kernel_time_sec", "macro_f1"]
        ].mean()
    n = scalability_df["n_samples"]
    kt = scalability_df["kernel_time_sec"]
    f1 = scalability_df["macro_f1"]

    # Kernel time vs n (should be O(N^2))
    ax1.plot(n, kt, "o-", color="#FF9800", linewidth=2.5, markersize=8, label="Kernel time")
    # Reference O(N^2) line
    n_ref = np.linspace(n.min(), n.max(), 50)
    scale = kt.min() / n.min()**2
    ax1.plot(n_ref, scale * n_ref**2, "--", color="gray", alpha=0.6, label="O(N²) reference")
    ax1.set_xlabel("Training Set Size (N)")
    ax1.set_ylabel("Kernel Computation Time (s)")
    ax1.set_title("Scalability: Kernel Time vs N", fontweight="bold")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # F1 vs n
    ax2.plot(n, f1, "s-", color=ACCENT, linewidth=2.5, markersize=8)
    ax2.set_xlabel("Training Set Size (N)")
    ax2.set_ylabel("Macro-F1")
    ax2.set_title("Performance vs Training Set Size", fontweight="bold")
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1.05)

    plt.tight_layout()
    return _save_fig(fig, name, figures_dir)


# -----------------------------------------------------------------------------
# Fig 14: Confusion Matrix
# -----------------------------------------------------------------------------

def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    title: str = "Confusion Matrix",
    figures_dir: str = "results/figures",
    name: str = "fig14_confusion_matrix",
) -> str:
    fig, ax = plt.subplots(figsize=(max(6, len(class_names) * 1.2),
                                     max(5, len(class_names) * 1.0)))
    # Normalize
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-10)
    sns.heatmap(
        cm_norm, annot=cm if len(class_names) <= 8 else None,
        fmt="d" if len(class_names) <= 8 else None,
        cmap="Blues", ax=ax,
        xticklabels=class_names[:cm.shape[1]],
        yticklabels=class_names[:cm.shape[0]],
        linewidths=0.5, linecolor="white",
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontweight="bold")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    return _save_fig(fig, name, figures_dir)


# -----------------------------------------------------------------------------
# Fig 16: Ablation comparison
# -----------------------------------------------------------------------------

def plot_ablation_comparison(
    ablation_df: pd.DataFrame,
    figures_dir: str = "results/figures",
    name: str = "fig16_ablation_comparison",
) -> str:
    metrics = ["global_macro_f1", "worst_client_f1", "fairness_gap"]
    metric_labels = ["Global Macro-F1", "Worst-Client F1", "Fairness Gap"]
    if "status" in ablation_df.columns:
        ablation_df = ablation_df[ablation_df["status"] == "completed"]
    if "seed" in ablation_df.columns:
        ablation_df = ablation_df.groupby("ablation", as_index=False)[
            [m for m in metrics if m in ablation_df.columns]
        ].mean()
    n_abl = len(ablation_df)

    fig, axes = plt.subplots(1, len(metrics), figsize=(14, 5))
    colors = PALETTE[:n_abl]

    for ax, metric, label in zip(axes, metrics, metric_labels):
        if metric not in ablation_df.columns:
            continue
        values = ablation_df[metric].tolist()
        abls = ablation_df["ablation"].tolist()
        bars = ax.bar(range(n_abl), values, color=colors, edgecolor="white", linewidth=0.5)
        ax.set_xticks(range(n_abl))
        ax.set_xticklabels(abls, rotation=30, ha="right", fontsize=9)
        ax.set_ylabel(label)
        ax.set_title(label, fontweight="bold")
        ax.grid(True, alpha=0.3, axis="y")

        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    plt.suptitle("Ablation Study Comparison", fontweight="bold", y=1.02)
    plt.tight_layout()
    return _save_fig(fig, name, figures_dir)


# -----------------------------------------------------------------------------
# Fig 15: Client Fairness Plot
# -----------------------------------------------------------------------------

def plot_client_fairness(
    client_f1s: List[float],
    round_num: int,
    figures_dir: str = "results/figures",
    name: str = "fig15_client_fairness",
) -> str:
    n = len(client_f1s)
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = [PALETTE[i] for i in range(n)]
    bars = ax.bar(range(n), client_f1s, color=colors, edgecolor="white")
    ax.axhline(y=np.mean(client_f1s), color="gray", linestyle="--",
                linewidth=1.5, label=f"Mean F1 = {np.mean(client_f1s):.4f}")
    for bar, val in zip(bars, client_f1s):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=10)
    ax.set_xlabel("Client ID")
    ax.set_ylabel("Macro-F1")
    ax.set_title(f"Client F1 Distribution (Round {round_num})", fontweight="bold")
    ax.set_xticks(range(n))
    ax.set_xticklabels([f"C{i}" for i in range(n)])
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    return _save_fig(fig, name, figures_dir)


# -----------------------------------------------------------------------------
# Fig 11: Communication vs Performance
# -----------------------------------------------------------------------------

def plot_communication_vs_performance(
    round_metrics: List[Dict],
    figures_dir: str = "results/figures",
    name: str = "fig11_communication_vs_performance",
) -> str:
    comm = [m.get("cumulative_upload_bytes", 0) / 1024 for m in round_metrics]
    f1 = [m.get("global_val_macro_f1", m.get("global_train_macro_f1", 0))
          for m in round_metrics]
    rounds = [m["round"] for m in round_metrics]

    fig, ax = plt.subplots(figsize=(8, 5))
    sc = ax.scatter(comm, f1, c=rounds, cmap="viridis",
                    s=100, edgecolors="white", linewidth=0.5, zorder=3)
    ax.plot(comm, f1, "-", color="gray", alpha=0.5, linewidth=1.5)
    plt.colorbar(sc, label="Round")
    ax.set_xlabel("Cumulative Upload (KB)")
    ax.set_ylabel("Global Macro-F1")
    ax.set_title("Communication Cost vs Performance", fontweight="bold")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return _save_fig(fig, name, figures_dir)
