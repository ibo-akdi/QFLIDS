"""
=============================================================================
src/config.py — Centralized Configuration Management
=============================================================================
Project: Privacy-Preserving IIoT IDS via Federated Quantum Kernel SVM

All experiment parameters in one place. Load from YAML or use defaults.
=============================================================================
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml


# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
_DATA_ROOT_CANDIDATES = [
    PROJECT_ROOT.parent / "CICIOT23",
    PROJECT_ROOT.parent.parent / "CICIOT23",
]
DATA_ROOT = next(
    (candidate for candidate in _DATA_ROOT_CANDIDATES if candidate.exists()),
    _DATA_ROOT_CANDIDATES[0],
)
RESULTS_DIR  = PROJECT_ROOT / "results"
LOGS_DIR     = PROJECT_ROOT / "logs"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
CONFIGS_DIR  = PROJECT_ROOT / "configs"
PROGRESS_DIR = PROJECT_ROOT / "progress"

TRAIN_CSV = DATA_ROOT / "train"    / "train.csv"
TEST_CSV  = DATA_ROOT / "test"     / "test.csv"
VAL_CSV   = DATA_ROOT / "validation" / "validation.csv"


# ─────────────────────────────────────────────────────────────────────────────
# Label Taxonomy — CICIoT2023 real class names → category mapping
# ─────────────────────────────────────────────────────────────────────────────

# Ground truth mapping derived from inspecting real CICIoT2023 labels
LABEL_TAXONOMY: Dict[str, str] = {
    # Benign
    "BenignTraffic":            "Benign",

    # DDoS family
    "DDoS-ICMP_Flood":          "DDoS",
    "DDoS-UDP_Flood":           "DDoS",
    "DDoS-TCP_Flood":           "DDoS",
    "DDoS-SYN_Flood":           "DDoS",
    "DDoS-PSHACK_Flood":        "DDoS",
    "DDoS-RSTFINFlood":         "DDoS",
    "DDoS-SynonymousIP_Flood":  "DDoS",
    "DDoS-ICMP_Fragmentation":  "DDoS",
    "DDoS-UDP_Fragmentation":   "DDoS",
    "DDoS-ACK_Fragmentation":   "DDoS",
    "DDoS-HTTP_Flood":          "DDoS",
    "DDoS-SlowLoris":           "DDoS",

    # DoS family
    "DoS-UDP_Flood":            "DoS",
    "DoS-TCP_Flood":            "DoS",
    "DoS-SYN_Flood":            "DoS",
    "DoS-HTTP_Flood":           "DoS",

    # Mirai botnet
    "Mirai-greeth_flood":       "Mirai",
    "Mirai-udpplain":           "Mirai",
    "Mirai-greip_flood":        "Mirai",

    # Reconnaissance
    "Recon-HostDiscovery":      "Recon",
    "Recon-OSScan":             "Recon",
    "Recon-PortScan":           "Recon",
    "Recon-PingSweep":          "Recon",
    "VulnerabilityScan":        "Recon",

    # Spoofing / MITM
    "MITM-ArpSpoofing":         "Spoofing",
    "DNS_Spoofing":             "Spoofing",

    # Web attacks
    "DictionaryBruteForce":     "BruteForce",
    "BrowserHijacking":         "Web",
    "SqlInjection":             "Web",
    "CommandInjection":         "Web",
    "XSS":                      "Web",
    "Backdoor_Malware":         "Malware",
    "Uploading_Attack":         "Web",
}

# Ordered categories for display/encoding
CATEGORIES = [
    "Benign", "DDoS", "DoS", "Mirai", "Recon", "Spoofing",
    "Web", "BruteForce", "Malware",
]


@dataclass
class DataConfig:
    """Dataset and preprocessing configuration."""
    train_csv: str = str(TRAIN_CSV)
    test_csv: str  = str(TEST_CSV)
    val_csv: str   = str(VAL_CSV)

    # Sampling limits (quantum kernel O(N^2) constraint)
    n_train_quantum: int = 300     # quantum subset for QSVM
    n_test_quantum: int  = 100
    n_val_quantum: int   = 80

    n_train_classical: int = 5000  # classical baselines can use more
    n_test_classical: int  = 2000
    min_samples_per_raw_label: int = 1  # floor for class-aware quantum subsets
    # Optional per-split overrides support separate natural-prior and rare-class
    # protocols while keeping the legacy shared floor for existing configs.
    min_train_samples_per_raw_label: Optional[int] = None
    min_val_samples_per_raw_label: Optional[int] = None
    min_test_samples_per_raw_label: Optional[int] = None

    # Strict content-grouped data is an explicit opt-in. Legacy configs keep
    # the historical independent-file sampling behavior.
    clean_protocol: Optional[str] = None
    clean_data_dir: str = "results/clean_data_validation"

    # Label mode
    task: str = "binary"           # "binary" | "multiclass"

    # Preprocessing
    # `federated_statistics` is an opt-in protocol implemented by the dedicated
    # federated preprocessing runner; the legacy dataset builder remains default.
    preprocessing_mode: str = "centralized_legacy"
    n_pca_components: int = 4      # = n_qubits
    pca_random_state: int = 42
    angle_range_min: float = 0.0
    angle_range_max: float = 3.14159265358979  # pi

    # Stratified sampling
    stratify: bool = True
    random_seed: int = 42

    # Data leakage check
    check_leakage: bool = True


@dataclass
class QuantumConfig:
    """Quantum circuit and kernel configuration."""
    n_qubits: int = 4
    n_layers: int = 2             # IQP encoding layers
    kernel_type: str = "iqp_zzfm" # "iqp_zzfm" | "angle_only"

    # NISQ noise
    noise_enabled: bool = False
    noise_type: str = "depolarizing+phase_damping"
    p_depolarizing: float = 0.01
    p_phase_damping: float = 0.005
    p_amplitude_damping: float = 0.0
    p_readout_error: float = 0.01

    # Shots (0 = statevector/exact)
    n_shots: int = 0
    # NISQ noise sweep training Gram size; 0 means use the full configured set.
    n_noise_samples: int = 30
    n_noise_test_samples: int = 30


@dataclass
class SVMConfig:
    """SVM classifier configuration."""
    C: float = 5.0
    class_weight: str = "balanced"
    probability: bool = True
    random_state: int = 42


@dataclass
class FederatedConfig:
    """Federated learning configuration."""
    n_clients: int = 3
    n_rounds: int = 5
    client_fraction: float = 1.0    # only 1.0 is supported; all clients participate

    # Non-IID partition
    partition_type: str = "dirichlet"  # "iid" | "dirichlet" | "class_sharding"
    dirichlet_alpha: float = 0.5

    # Aggregation strategy
    # Supported: fed_sample, fed_class, legacy fed_class_noise,
    # fed_noise, fed_class_noise_aware, uniform, coordinate_median.
    aggregation: str = "fed_class_noise"  # Existing default retained for result compatibility.

    # Primal linear SVM optimization in the shared Nyström feature space.
    optimizer: str = "sgd"
    local_epochs: int = 1
    learning_rate: float = 0.1
    regularization: float = 0.2
    multiclass_strategy: str = "crammer_singer"  # "crammer_singer" | "one_vs_rest"

    # Class-aware weight params
    class_weight_exponent: float = 0.5  # 0=disabled, 1=full class coverage

    # Noise-aware weight params
    noise_weight_exponent: float = 0.5  # 0=disabled, 1=full noise penalty

    # Kernel sharing strategy
    kernel_sharing: str = "support_vectors"  # "full" | "support_vectors" | "nystrom" | "sketch"
    n_nystrom_landmarks: int = 50
    # Shared kernel landmarks are synthetic by default so no private training
    # row is moved into the server's global model state.
    landmark_source: str = "synthetic"  # "synthetic" | "public_calibration" | "train_holdout"
    nystrom_ridge: float = 1e-6
    nystrom_eigenvalue_relative_tolerance: float = 1e-8
    nystrom_eigenvalue_absolute_tolerance: float = 1e-10
    # Locality-mode class summaries with fewer observations are omitted at the
    # server boundary; this does not provide formal privacy.
    min_class_count_to_share: int = 5

    # Kernel subsample per client (O(N^2) limit)
    kernel_subsample: int = 60

    # Checkpoint every N rounds
    checkpoint_every: int = 2

    # Client selection
    random_client_selection: bool = False  # unsupported; raises if enabled by runner
    random_seed: int = 42
    proximal_mu: float = 0.0  # FedProx local penalty; 0 preserves ordinary local SGD.


@dataclass
class PrivacyConfig:
    """Privacy configuration."""
    mode: str = "locality"       # "none" | "locality" | "dp"

    # Differential Privacy (DP) settings
    dp_epsilon: float = float("inf")
    dp_delta: float = 1e-5
    dp_clip_norm: float = 1.0
    dp_noise_multiplier: float = 0.0  # computed from epsilon/delta if mode=dp
    # Must be explicitly selected for DP runs. "simulation" is deterministic
    # research RNG; "secure" uses the operating-system CSPRNG.
    dp_randomness_mode: Optional[str] = None


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration."""
    name: str = "default"
    seeds: List[int] = field(default_factory=lambda: [42, 123, 2026])

    data: DataConfig = field(default_factory=DataConfig)
    quantum: QuantumConfig = field(default_factory=QuantumConfig)
    svm: SVMConfig = field(default_factory=SVMConfig)
    federated: FederatedConfig = field(default_factory=FederatedConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    # Optional run matrix for E9; each mapping is interpreted by the ablation runner.
    ablation_variants: List[Dict[str, Any]] = field(default_factory=list)

    # Results
    results_dir: str = str(RESULTS_DIR)
    save_artifacts: bool = True
    log_level: str = "INFO"


# ─────────────────────────────────────────────────────────────────────────────
# Config I/O
# ─────────────────────────────────────────────────────────────────────────────

def load_config(path: str) -> ExperimentConfig:
    """Load experiment config from YAML file."""
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    cfg = ExperimentConfig(name=raw.get("name", "loaded"))
    cfg.ablation_variants = list(raw.get("ablations", raw.get("ablation_variants", [])))

    if "data" in raw:
        for k, v in raw["data"].items():
            if hasattr(cfg.data, k):
                if k in ("train_csv", "test_csv", "val_csv") and (v is None or (isinstance(v, str) and not v.strip())):
                    continue
                setattr(cfg.data, k, v)

    if "quantum" in raw:
        for k, v in raw["quantum"].items():
            if hasattr(cfg.quantum, k):
                setattr(cfg.quantum, k, v)

    if "svm" in raw:
        for k, v in raw["svm"].items():
            if hasattr(cfg.svm, k):
                setattr(cfg.svm, k, v)

    if "federated" in raw:
        for k, v in raw["federated"].items():
            if hasattr(cfg.federated, k):
                setattr(cfg.federated, k, v)

    if "privacy" in raw:
        for k, v in raw["privacy"].items():
            if hasattr(cfg.privacy, k):
                setattr(cfg.privacy, k, v)

    if "seeds" in raw:
        cfg.seeds = raw["seeds"]

    return cfg


def save_config(cfg: ExperimentConfig, path: str) -> None:
    """Save experiment config snapshot to YAML."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.dump(asdict(cfg), f, default_flow_style=False, allow_unicode=True)


def get_default_config(name: str = "default") -> ExperimentConfig:
    """Return default experiment configuration."""
    cfg = ExperimentConfig(name=name)
    return cfg
