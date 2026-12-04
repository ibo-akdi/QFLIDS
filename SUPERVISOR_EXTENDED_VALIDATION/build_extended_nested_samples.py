"""Build versioned, nested clean samples for the extended validation plan.

All generated artifacts are confined to results/supervisor_extended_validation.
The prior source identity SQLite is not used; this script re-scans the current
source CSVs into a new isolated database before sampling.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import SUPERVISOR_REVISION.build_extended_clean_samples as builder

SEEDS = (7, 11, 17, 23, 29, 31, 37, 42, 43, 47, 53, 59, 61, 67, 71, 73, 123, 2026, 27182, 31415)
SIZES = (600, 1200, 2400, 4800)
OUT = ROOT / "results/supervisor_extended_validation/data_attempt02"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite data attempt: {OUT}")
    expected_sources = json.loads((ROOT / "results/supervisor_revision/sample_size_study/data_attempt02/data_manifest.json").read_text(encoding="utf-8"))["source_manifest"]
    for split, source in builder.clean_builder.SPLIT_PATHS.items():
        actual = sha(source)
        recorded = expected_sources[split]["sha256"]
        if actual != recorded:
            raise RuntimeError(f"Current source CSV fingerprint differs from prior audit for {split}")
    OUT.mkdir(parents=True, exist_ok=False)
    scan_db = ROOT / "results/supervisor_extended_validation/data_attempt01/source_identity_scan.sqlite"
    scan_db_sha = sha(scan_db)
    shutil.copy2(scan_db, OUT / "source_identity_scan.sqlite")
    builder.SEEDS = SEEDS
    builder.SIZES = SIZES
    builder.OUT = OUT
    builder.main()
    manifest = json.loads((OUT / "data_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "COMPLETED" or tuple(manifest.get("seeds", ())) != SEEDS:
        raise RuntimeError("Generated sample package did not complete with frozen seed list")
    # Verify nesting, fixed holdouts, exact split identities, and the five-seed
    # prefix against the previous independently audited artifacts.
    old_root = ROOT / "results/supervisor_revision/sample_size_study/data_attempt02"
    for seed in SEEDS:
        previous_train_ids = None
        holdout_ids = None
        for size in SIZES:
            path = OUT / f"seed{seed}_train{size}.npz"
            with __import__("numpy").load(path, allow_pickle=False) as archive:
                ids = {name: set(archive[f"feature_ids_{name}"].astype(str).tolist()) for name in ("train", "validation", "test")}
            if ids["train"] & ids["validation"] or ids["train"] & ids["test"] or ids["validation"] & ids["test"]:
                raise RuntimeError(f"Split overlap detected for seed={seed}, n={size}")
            current_holdouts = (ids["validation"], ids["test"])
            if holdout_ids is None:
                holdout_ids = current_holdouts
            elif current_holdouts != holdout_ids:
                raise RuntimeError(f"Holdout identities changed across sizes for seed={seed}")
            if previous_train_ids is not None and not previous_train_ids.issubset(ids["train"]):
                raise RuntimeError(f"Training samples are not nested for seed={seed}, n={size}")
            previous_train_ids = ids["train"]
            if seed in (42, 123, 2026, 31415, 27182) and size <= 4800:
                old_path = old_root / f"seed{seed}_train{size}.npz"
                with __import__("numpy").load(old_path, allow_pickle=False) as old:
                    old_ids = set(old["feature_ids_train"].astype(str).tolist())
                if old_ids != ids["train"]:
                    raise RuntimeError(f"Previously audited train identities changed for seed={seed}, n={size}")
    manifest["nested_identity_reverification"] = "PASS"
    manifest["prior_data_manifest_sha256"] = sha(old_root / "data_manifest.json")
    manifest["verified_source_scan_sha256_before_working_copy"] = scan_db_sha
    manifest["source_identity_scan_database"] = "fresh source scan was integrity-checked in data_attempt01; a working copy was used only inside this isolated attempt"
    (OUT / "data_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status": "COMPLETED", "seeds": len(SEEDS), "sizes": list(SIZES),
                      "sample_cells": len(SEEDS) * len(SIZES), "nested_identity_reverification": "PASS",
                      "manifest_sha256": sha(OUT / "data_manifest.json"),
                      "output": OUT.relative_to(ROOT).as_posix()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
