"""Isolated wrapper around the already-audited central model study code.

Each seed/size cell is one fail-closed output. Model definitions and selection
logic are imported unchanged from SUPERVISOR_REVISION.run_supervisor_model_studies.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from SUPERVISOR_EXTENDED_VALIDATION import model_cell_runner as models

SEEDS = (7, 11, 17, 23, 29, 31, 37, 42, 43, 47, 53, 59, 61, 67, 71, 73, 123, 2026, 27182, 31415)
SMALL_SIZES = (600, 1200, 2400, 4800)
LARGE_SEEDS = (42, 123, 2026, 31415, 27182)
LARGE_SIZES = (10000, 25000, 50000)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("small", "large_pilot"), required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--size", type=int)
    args = parser.parse_args(argv)
    if args.phase == "small":
        if args.seed not in SEEDS or args.size not in SMALL_SIZES:
            parser.error("small phase requires an allowlisted seed and n in 600/1200/2400/4800")
        data_root = ROOT / "results/supervisor_extended_validation/data_attempt02"
        out_root = ROOT / "results/supervisor_extended_validation/central_small_attempt02"
    else:
        if args.seed not in LARGE_SEEDS or args.size not in LARGE_SIZES:
            parser.error("large_pilot requires one of the five frozen seeds and n in 10000/25000/50000")
        data_root = ROOT / "results/supervisor_extended_validation/large_sample_data_attempt01"
        out_root = ROOT / "results/supervisor_extended_validation/central_large_attempt02"
    manifest_path = data_root / "data_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Clean data manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "COMPLETED" or int(args.seed) not in [int(x) for x in manifest.get("seeds", [])]:
        raise RuntimeError("Seed is not covered by a completed clean sample manifest")
    data_file = data_root / f"seed{args.seed}_train{args.size}.npz"
    if not data_file.is_file():
        raise FileNotFoundError(data_file)
    item_manifest_path = data_root / f"seed{args.seed}_train{args.size}.manifest.json"
    if not item_manifest_path.is_file():
        raise FileNotFoundError(item_manifest_path)
    item = json.loads(item_manifest_path.read_text(encoding="utf-8"))
    indexed = manifest.get("samples", {}).get(str(args.seed), {}).get(str(args.size), {})
    data_sha = sha(data_file)
    if item.get("artifact_sha256") != data_sha or indexed.get("artifact_sha256") != data_sha:
        raise RuntimeError("NPZ fingerprint differs from its per-cell/root manifests")
    import numpy as np
    from src.config import CATEGORIES
    with np.load(data_file, allow_pickle=False) as archive:
        expected_sizes = {"train": int(args.size), "validation": 1000, "test": 5000}
        ids = {}
        for split, size in expected_sizes.items():
            x = archive[f"X_{split}"]
            y = archive[f"raw_labels_{split}"].astype(str)
            row_ids = archive[f"feature_ids_{split}"].astype(str)
            if x.shape != (size, 46) or len(y) != size or len(row_ids) != size:
                raise RuntimeError(f"Wrong {split} artifact shape in {data_file.name}")
            if len(set(row_ids.tolist())) != size or not np.isfinite(x).all():
                raise RuntimeError(f"Duplicates/non-finite values in {split} artifact")
            ids[split] = set(row_ids.tolist())
        if ids["train"] & ids["validation"] or ids["train"] & ids["test"] or ids["validation"] & ids["test"]:
            raise RuntimeError("Train/validation/test feature identities overlap")
        train_labels = set(archive["raw_labels_train"].astype(str).tolist())
    from src.data_pipeline import encode_labels
    _encoded, _mapping, class_names = encode_labels(list(train_labels), task="multiclass")
    if tuple(class_names) != tuple(CATEGORIES):
        raise RuntimeError("Fixed nine-class order differs from the frozen experiment config")
    out = out_root / f"seed{args.seed}_n{args.size}"
    if out.exists():
        raise FileExistsError(f"Refusing to overwrite model output: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    models.main(["--phase", "small" if args.phase == "small" else "large",
                 "--seed", str(args.seed), "--size", str(args.size)])
    run_manifest_path = out / "run_manifest.json"
    run_manifest = json.loads(run_manifest_path.read_text(encoding="utf-8"))
    run_manifest.update({"extended_driver_sha256": sha(Path(__file__)),
                         "base_model_study_runner_sha256": sha(ROOT / "SUPERVISOR_REVISION/run_supervisor_model_studies.py"),
                         "extended_config_sha256": sha(ROOT / "SUPERVISOR_EXTENDED_VALIDATION/experiment_config.json"),
                         "data_manifest_sha256": sha(manifest_path), "data_npz_sha256": sha(data_file),
                         "phase": args.phase, "seed": int(args.seed), "train_size": int(args.size),
                         "cell_status": "COMPLETED"})
    run_manifest_path.write_text(json.dumps(run_manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"status":"COMPLETED","seed":args.seed,"train_size":args.size,
                      "output":out.relative_to(ROOT).as_posix(),
                      "results_sha256":run_manifest.get("results_sha256")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
