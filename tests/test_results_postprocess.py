import pandas as pd

from src.results_postprocess import finalize_full_results


def test_finalize_full_results_handles_summary_without_expected_columns(tmp_path):
    baseline_dir = tmp_path / "full" / "seed_42" / "baselines"
    baseline_dir.mkdir(parents=True)
    pd.DataFrame([{
        "model": "QKSVM",
        "family": "centralized",
        "seed": 42,
        "fpr": 0.25,
    }]).to_csv(baseline_dir / "table_complete_model_comparison.csv", index=False)
    summary_path = baseline_dir / "table_complete_model_summary.csv"
    pd.DataFrame([{ "label": "legacy summary" }]).to_csv(summary_path, index=False)

    result = finalize_full_results(tmp_path)

    assert result["multiclass_fpr_rows_corrected"] == 0
    assert result["scalability_seed_sample_counts"] == 0
    assert pd.read_csv(summary_path).columns.tolist() == ["label"]
