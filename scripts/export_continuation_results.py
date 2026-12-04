from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "continuation_20261018"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "phase13_figures"
TABLES.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)


def read(relative: str) -> pd.DataFrame:
    path = RESULTS / relative
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def save_figure(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def standardize_comm(frame: pd.DataFrame, suite: str, scenario_col: str) -> pd.DataFrame:
    out = pd.DataFrame({
        "suite": suite,
        "scenario": frame[scenario_col].astype(str) if scenario_col in frame else suite,
        "seed": frame["seed"] if "seed" in frame else np.nan,
        "n_clients": frame["n_clients"] if "n_clients" in frame else np.nan,
        "n_rounds": frame["n_rounds"] if "n_rounds" in frame else np.nan,
        "communication_bytes": frame["total_comm_bytes"] if "total_comm_bytes" in frame else np.nan,
        "macro_f1": frame["global_macro_f1"] if "global_macro_f1" in frame else frame.get("macro_f1", np.nan),
        "balanced_accuracy": frame["balanced_accuracy"] if "balanced_accuracy" in frame else frame.get("test_balanced_accuracy", np.nan),
        "fairness_gap": frame["fairness_gap"] if "fairness_gap" in frame else np.nan,
        "runtime_sec": frame["runtime_sec"] if "runtime_sec" in frame else np.nan,
    })
    return out


# Harmonized article-ready tables, retaining the source CSVs separately.
table_sources = {
    "table_model_comparison.csv": "phase10_baseline/baselines/table_model_comparison.csv",
    "table_federated_results.csv": "phase5_rare_federated/federated/raw_results.csv",
    "table_non_iid_results.csv": "phase4_retry/non_iid/table_non_iid_results.csv",
    "table_aggregation_results.csv": "phase6_aggregation/aggregation/table_aggregation_results.csv",
    "table_noise_results.csv": "phase7_nisq/nisq/table_noise_results.csv",
    "table_privacy_results.csv": "phase9_privacy/privacy/privacy_tradeoff.csv",
    "table_ablation_results.csv": "phase10_ablation/ablations/ablation_results.csv",
    "table_scalability_results.csv": "phase11_scalability/scalability/scalability_results.csv",
}
for target, source in table_sources.items():
    read(source).to_csv(TABLES / target, index=False)

comm_frames = [
    standardize_comm(read("phase4_retry/non_iid/table_non_iid_results.csv"), "non_iid", "partition_type"),
    standardize_comm(read("phase5_rare_federated/federated/raw_results.csv"), "federated_multiclass", "aggregation"),
    standardize_comm(read("phase6_aggregation/aggregation/table_aggregation_results.csv"), "aggregation", "strategy"),
    standardize_comm(read("phase8_noise_aggregation/table_noise_aggregation_results.csv"), "noise_aggregation", "strategy"),
    standardize_comm(read("phase9_privacy/privacy/privacy_tradeoff.csv"), "privacy", "epsilon"),
    standardize_comm(read("phase10_ablation/ablations/ablation_results.csv"), "ablation", "ablation"),
    standardize_comm(read("phase11_scalability/client_count/table_client_scalability_results.csv"), "client_scalability", "n_clients"),
]
pd.concat(comm_frames, ignore_index=True).to_csv(TABLES / "table_communication_results.csv", index=False)

# Aggregation: mean and three-seed t-based 95% intervals.
summary = read("phase6_aggregation/aggregation/summary_results.csv")
macro = summary[summary["metric"] == "global_macro_f1"].copy()
fig, ax = plt.subplots(figsize=(8.5, 4.8))
x = np.arange(len(macro))
means = macro["mean"].to_numpy()
low = means - macro["ci_low"].to_numpy()
high = macro["ci_high"].to_numpy() - means
ax.bar(x, means, color=["#287271", "#E09F3E", "#9E2A2B"], width=.62)
ax.errorbar(x, means, yerr=np.vstack([low, high]), fmt="none", ecolor="#252525", capsize=5)
ax.set_xticks(x, macro["strategy"], rotation=12, ha="right")
ax.set_ylabel("Global Macro-F1")
ax.set_title("Aggregation comparison (3 seeds; 95% t intervals)")
ax.grid(axis="y", alpha=.25)
save_figure(fig, "fig_phase6_aggregation_macro_f1")

# Noise effects on predictive and kernel quality.
noise = read("phase7_nisq/nisq/table_noise_results.csv")
fig, ax = plt.subplots(figsize=(10, 5))
x = np.arange(len(noise))
ax.bar(x, noise["macro_f1"], color="#4F6D7A", alpha=.9)
ax.set_ylabel("Macro-F1")
ax.set_ylim(0, 1)
ax.set_xticks(x, noise["scenario"], rotation=25, ha="right")
ax.set_title("NISQ noise: task score and clean-kernel similarity")
ax.set_xlabel("Noise scenario")
ax2 = ax.twinx()
ax2.plot(x, noise["kernel_similarity"], color="#C44536", marker="o", linewidth=2)
ax2.set_ylabel("Kernel similarity to clean")
ax2.set_ylim(0, 1.05)
ax.grid(axis="y", alpha=.2)
save_figure(fig, "fig_phase7_nisq_noise_sweep")

# Heterogeneous backend comparison and quality-aware weights.
hetero = read("phase7_heterogeneous/heterogeneous/table_heterogeneous_results.csv")
fig, ax = plt.subplots(figsize=(7.5, 4.6))
x = np.arange(len(hetero))
width = .36
ax.bar(x - width / 2, hetero["global_macro_f1"], width, label="Global Macro-F1", color="#287271")
ax.bar(x + width / 2, hetero["fairness_gap"], width, label="Fairness gap", color="#E09F3E")
ax.set_xticks(x, ["Homogeneous", "Heterogeneous"])
ax.set_ylim(0, 1)
ax.legend(frameon=False)
ax.set_title("Homogeneous vs heterogeneous client noise")
save_figure(fig, "fig_phase7_heterogeneous_clients")

# Privacy sweep; epsilon order is shown categorically because the clean case is infinity.
privacy = read("phase9_privacy/privacy/privacy_tradeoff.csv")
privacy = privacy.sort_values("epsilon", ascending=False, na_position="first")
labels = ["No DP" if np.isinf(v) else f"ε={v:g}" for v in privacy["epsilon"]]
fig, ax = plt.subplots(figsize=(7.5, 4.6))
ax.plot(labels, privacy["macro_f1"], marker="o", color="#386641", linewidth=2)
ax.set_ylabel("Macro-F1")
ax.set_title("Client-update DP utility diagnostic (one seed)")
ax.grid(alpha=.25)
save_figure(fig, "fig_phase9_privacy_utility")

# Sample-size scalability.
scale = read("phase11_scalability/scalability/scalability_results.csv")
fig, ax = plt.subplots(figsize=(7.5, 4.6))
ax.plot(scale["n_samples"], scale["kernel_time_sec"], marker="o", label="Kernel seconds", color="#386641")
ax.set_xlabel("Training samples")
ax.set_ylabel("Kernel time (s)")
ax2 = ax.twinx()
ax2.plot(scale["n_samples"], scale["macro_f1"], marker="s", label="Macro-F1", color="#BC4749")
ax2.set_ylabel("Macro-F1")
ax.set_title("Kernel sample-size scalability")
ax.grid(alpha=.25)
lines = ax.get_lines() + ax2.get_lines()
ax.legend(lines, [line.get_label() for line in lines], frameon=False, loc="upper left")
save_figure(fig, "fig_phase11_sample_scalability")

# Client-count scalability and communication.
clients = read("phase11_scalability/client_count/table_client_scalability_results.csv")
fig, ax = plt.subplots(figsize=(7.5, 4.6))
ax.plot(clients["n_clients"], clients["total_comm_bytes"] / 1024, marker="o", color="#386641")
ax.set_xlabel("Number of clients")
ax.set_ylabel("Serialized communication (KB)")
ax2 = ax.twinx()
ax2.plot(clients["n_clients"], clients["global_macro_f1"], marker="s", color="#BC4749")
ax2.set_ylabel("Global Macro-F1")
ax.set_title("Client count: communication and utility")
ax.grid(alpha=.25)
save_figure(fig, "fig_phase11_client_scalability")

# Rare-class recalls across the three federated seeds.
federated = read("phase5_rare_federated/federated/raw_results.csv")
recall_cols = [c for c in federated.columns if c.lower().startswith("per_class_recall_")]
if recall_cols:
    means = federated[recall_cols].apply(pd.to_numeric, errors="coerce").mean().dropna()
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.bar([name.removeprefix("per_class_recall_") for name in means.index], means.values,
           color="#4F6D7A")
    ax.set_ylabel("Mean recall")
    ax.set_ylim(0, 1)
    ax.set_title("Rare-class federated recall (3 seeds; diagnostic split)")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=.2)
    save_figure(fig, "fig_phase5_rare_class_recall")

manifest = {
    "created_from": "results/continuation_20261018/** source CSVs",
    "tables_dir": str(TABLES.relative_to(ROOT)),
    "figures_dir": str(FIGURES.relative_to(ROOT)),
    "figures": sorted(p.name for p in FIGURES.glob("*.png")),
    "table_count": len(list(TABLES.glob("*.csv"))),
}
(TABLES / "export_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
print(json.dumps(manifest, indent=2))
