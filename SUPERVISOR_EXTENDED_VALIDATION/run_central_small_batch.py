"""Fail-closed serial runner for the frozen 20-seed x 4-size central matrix."""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (7, 11, 17, 23, 29, 31, 37, 42, 43, 47, 53, 59, 61, 67, 71, 73, 123, 2026, 27182, 31415)
SIZES = (600, 1200, 2400, 4800)
CLASSES = ("Benign", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web", "BruteForce", "Malware")
DATA = ROOT / "results/supervisor_extended_validation/data_attempt02"
OUT = ROOT / "results/supervisor_extended_validation/central_small_attempt02"
BATCH = ROOT / "results/supervisor_extended_validation/central_small_batch_attempt01"
OLD = ROOT / "results/supervisor_revision/sample_size_study/runs_attempt02/results.json"


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-10)


def verify_metric(metric: dict, class_order=CLASSES):
    cm = np.asarray(metric["confusion_matrix"], dtype=np.int64)
    if cm.shape != (9, 9) or (cm < 0).any():
        raise RuntimeError("Confusion matrix must be nonnegative fixed-9 9x9")
    support = cm.sum(axis=1)
    pred = cm.sum(axis=0)
    recall = np.divide(cm.diagonal(), support, out=np.zeros(9, dtype=float), where=support != 0)
    precision = np.divide(cm.diagonal(), pred, out=np.zeros(9, dtype=float), where=pred != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(9, dtype=float), where=(precision + recall) != 0)
    total = int(cm.sum())
    values = {"accuracy": float(cm.diagonal().sum() / total),
              "balanced_accuracy": float(recall.mean()),
              "macro_f1_fixed_9": float(f1.mean()),
              "weighted_f1": float((f1 * support).sum() / total)}
    for key, value in values.items():
        if not close(metric[key], value):
            raise RuntimeError(f"Confusion-matrix arithmetic mismatch for {key}: {metric[key]} != {value}")
    pcs = metric.get("per_class", {})
    for i, name in enumerate(class_order):
        item = pcs[name]
        if int(item["support"]) != int(support[i]) or not close(item["precision"], precision[i]) or not close(item["recall"], recall[i]) or not close(item["f1"], f1[i]):
            raise RuntimeError(f"Per-class metric mismatch for {name}")


def old_completed() -> dict:
    doc = json.loads(OLD.read_text(encoding="utf-8"))
    if doc.get("status") != "COMPLETED":
        raise RuntimeError("Prior small study is not marked COMPLETED")
    rows = {}
    for row in doc["results"]:
        key = (int(row["seed"]), int(row["train_size"]))
        if key in rows:
            raise RuntimeError(f"Duplicate prior result cell: {key}")
        for model in row.get("models", {}).values():
            if model.get("status", "COMPLETED") == "COMPLETED":
                verify_metric(model["test_metrics"])
        rows[key] = row
    return rows


def verify_new(seed: int, size: int):
    folder = OUT / f"seed{seed}_n{size}"
    manifest_path, result_path = folder / "run_manifest.json", folder / "results.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "COMPLETED" or manifest.get("cell_status") != "COMPLETED":
        raise RuntimeError("New cell manifest is not COMPLETED")
    if sha(result_path) != manifest.get("results_sha256"):
        raise RuntimeError("results.json SHA-256 mismatch")
    npz = DATA / f"seed{seed}_train{size}.npz"
    data_sha = sha(npz)
    if manifest.get("data_npz_sha256") != data_sha:
        raise RuntimeError("Run-to-data fingerprint mismatch")
    doc = json.loads(result_path.read_text(encoding="utf-8"))
    if doc.get("status") != "COMPLETED" or len(doc.get("results", [])) != 1:
        raise RuntimeError("Result cell status or cardinality invalid")
    row = doc["results"][0]
    if int(row["seed"]) != seed or int(row["train_size"]) != size or row["data_sha256"] != data_sha:
        raise RuntimeError("Result cell identity mismatch")
    for model_name, model in row["models"].items():
        if model.get("status") == "NOT_RUN":
            continue
        verify_metric(model["test_metrics"])
        cp = model.get("checkpoint")
        if not cp:
            raise RuntimeError(f"Missing estimator checkpoint record for {model_name}")
        checkpoint = folder / cp["path"]
        if not checkpoint.is_file() or sha(checkpoint) != cp["checkpoint_file_sha256"]:
            raise RuntimeError(f"Estimator checkpoint verification failed: {model_name}")
    return {"seed": seed, "train_size": size, "status": "COMPLETED",
            "data_sha256": data_sha, "results_sha256": sha(result_path),
            "models": list(row["models"])}


def main():
    if BATCH.exists():
        raise FileExistsError(f"Refusing to overwrite batch status: {BATCH}")
    if not OLD.is_file():
        raise FileNotFoundError(OLD)
    previous = old_completed()
    BATCH.mkdir(parents=True, exist_ok=False)
    batch_path = BATCH / "batch_manifest.json"
    manifest = {"status": "RUNNING", "planned_cells": 80, "reused_prior_cells": [],
                "reused_current_attempt_cells": [], "completed_new_cells": [],
                "failed_cell": None, "not_run_cells": [], "stopped_at_unix": None,
                "old_results_sha256": sha(OLD), "data_manifest_sha256": sha(DATA / "data_manifest.json")}
    # A first end-to-end cell was completed and verified before the batch driver
    # was introduced; record it as an authorized current-attempt completion.
    seed7_pilot = OUT / "seed7_n600"
    if seed7_pilot.exists():
        pilot_doc = json.loads((seed7_pilot / "run_manifest.json").read_text(encoding="utf-8"))
        if pilot_doc.get("status") != "COMPLETED" or pilot_doc.get("cell_status") != "COMPLETED" or int(pilot_doc.get("seed", -1)) != 7 or int(pilot_doc.get("train_size", -1)) != 600:
            raise RuntimeError("Existing seed7/n600 pilot is not the verified authorized cell")
        manifest["completed_new_cells"].append(verify_new(7, 600))
    batch_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    planned = [(s, n) for s in SEEDS for n in SIZES]
    try:
        for seed, size in planned:
            key = (seed, size)
            if key in previous:
                row = previous[key]
                # Old hashes can be reused only where row identity and current NPZ bytes match.
                data_sha = sha(DATA / f"seed{seed}_train{size}.npz")
                if row.get("data_sha256") != data_sha:
                    raise RuntimeError(f"Prior result does not use current nested artifact for {seed}/{size}")
                manifest["reused_prior_cells"].append({"seed": seed, "train_size": size,
                                                        "data_sha256": data_sha, "status": "COMPLETED"})
                batch_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
                continue
            folder = OUT / f"seed{seed}_n{size}"
            if folder.exists():
                # Only accept a complete cell created earlier in this authorized batch.
                record = verify_new(seed, size)
                if any(x["seed"] == seed and x["train_size"] == size for x in manifest["completed_new_cells"]):
                    manifest["reused_current_attempt_cells"].append(record)
                    batch_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
                    continue
                raise FileExistsError(f"Unexpected existing output: {folder}")
            cmd = [sys.executable, str(ROOT / "SUPERVISOR_EXTENDED_VALIDATION/run_extended_central_studies.py"),
                   "--phase", "small", "--seed", str(seed), "--size", str(size)]
            log_path = BATCH / f"seed{seed}_n{size}.log"
            start = time.perf_counter()
            with log_path.open("xb") as log:
                proc = subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
            if proc.returncode != 0:
                manifest["failed_cell"] = {"seed": seed, "train_size": size, "returncode": proc.returncode,
                                           "log": log_path.name, "elapsed_seconds": time.perf_counter()-start}
                index = planned.index(key)
                manifest["not_run_cells"] = [{"seed": s, "train_size": n} for s,n in planned[index+1:]]
                manifest["status"] = "FAILED"
                manifest["stopped_at_unix"] = time.time()
                batch_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
                print(f"FAILED seed={seed} n={size}; stopped without continuing; see {log_path}", flush=True)
                return 1
            record = verify_new(seed, size)
            record["elapsed_seconds"] = time.perf_counter()-start
            manifest["completed_new_cells"].append(record)
            batch_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            print(f"COMPLETED seed={seed} n={size}", flush=True)
    except Exception as exc:
        manifest["status"] = "FAILED"
        manifest["failure"] = f"{type(exc).__name__}: {exc}"
        manifest["stopped_at_unix"] = time.time()
        batch_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        raise
    manifest["status"] = "COMPLETED"
    manifest["stopped_at_unix"] = time.time()
    batch_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("CENTRAL SMALL MATRIX COMPLETED: 20 seeds x 4 sizes", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
