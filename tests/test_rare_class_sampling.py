from collections import Counter
from pathlib import Path

import pandas as pd

from src.data_pipeline import load_ciciot2023_split, stratified_sample_indices


def test_raw_label_floor_preserves_minority_examples(tmp_path):
    rows = []
    rows.extend({"feature": float(i), "label": "DDoS-ICMP_Flood"} for i in range(40))
    rows.extend({"feature": float(100 + i), "label": "DictionaryBruteForce"} for i in range(4))
    csv_path = tmp_path / "tiny_ciciot.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    X, y, y_raw, class_names, report = load_ciciot2023_split(
        str(csv_path), n_total=10, min_samples_per_raw_label=3,
        task="multiclass", seed=11, return_report=True,
    )

    counts = Counter(y_raw.tolist())
    assert len(X) == 10
    assert counts["DictionaryBruteForce"] == 3
    assert counts["DDoS-ICMP_Flood"] == 7
    assert set(y.tolist()).issubset(set(range(len(class_names))))
    assert report["min_samples_per_raw_label"] == 3
    assert report["sampling_policy"] == "frequency_with_minimum_per_raw_label"


def test_proportional_stratified_indices_keep_distribution_and_exact_budget():
    import numpy as np

    y = np.asarray([0] * 80 + [1] * 15 + [2] * 5)
    first = stratified_sample_indices(y, n_samples=20, seed=31)
    second = stratified_sample_indices(y, n_samples=20, seed=31)

    assert np.array_equal(first, second)
    assert len(first) == 20
    assert len(np.unique(first)) == 20
    assert np.array_equal(np.bincount(y[first], minlength=3), [16, 3, 1])


def test_proportional_stratified_indices_raise_small_budget_to_class_floor():
    import numpy as np

    y = np.asarray([0] * 10 + [1] * 3 + [2])
    indices = stratified_sample_indices(y, n_samples=2, seed=4)

    assert len(indices) == 3
    assert np.all(np.bincount(y[indices], minlength=3) >= 1)


def test_natural_sampling_allows_zero_raw_label_floor_and_records_sample_identity(tmp_path):
    rows = [
        {"feature": float(i), "label": "BenignTraffic"}
        for i in range(8)
    ] + [
        {"feature": float(100 + i), "label": "DDoS-ICMP_Flood"}
        for i in range(2)
    ]
    csv_path = tmp_path / "natural.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    first = load_ciciot2023_split(
        str(csv_path), n_total=5, min_samples_per_raw_label=0,
        task="multiclass", seed=7, return_report=True,
    )
    second = load_ciciot2023_split(
        str(csv_path), n_total=5, min_samples_per_raw_label=0,
        task="multiclass", seed=7, return_report=True,
    )

    report = first[-1]
    assert len(first[0]) == 5
    assert report["sampling_policy"] == "frequency_proportional_without_floor"
    assert report["sampled_data_sha256"] == second[-1]["sampled_data_sha256"]
    assert report["source_file_identity"]["size_bytes"] == csv_path.stat().st_size


def test_academic_configs_separate_natural_and_rare_raw_label_support():
    from src.config import load_config

    project = Path(__file__).resolve().parents[1]
    natural = load_config(str(project / "configs" / "academic_natural.yaml"))
    rare = load_config(str(project / "configs" / "academic_rare_class.yaml"))

    assert (natural.data.n_train_quantum, natural.data.n_val_quantum,
            natural.data.n_test_quantum) == (600, 1000, 5000)
    assert (natural.data.min_train_samples_per_raw_label,
            natural.data.min_val_samples_per_raw_label,
            natural.data.min_test_samples_per_raw_label) == (0, 0, 0)
    assert (rare.data.n_train_quantum, rare.data.n_val_quantum,
            rare.data.n_test_quantum) == (600, 1000, 5000)
    assert (rare.data.min_train_samples_per_raw_label,
            rare.data.min_val_samples_per_raw_label,
            rare.data.min_test_samples_per_raw_label) == (10, 20, 100)
