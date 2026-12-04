"""Fail-closed subprocess limits and timestamped stage-event capture.

This utility does not change model algorithms. Use it to supervise a future
single-cell command; no experiment is launched by importing this module.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import threading
import time
from typing import Sequence

import psutil

STAGE_PREFIX = "[QFL_STAGE] "


def emit_stage(stage: str, event: str, **details) -> None:
    """Emit a machine-readable stage event to stdout for the external guard."""
    print(STAGE_PREFIX + json.dumps({"stage": stage, "event": event, **details},
                                    sort_keys=True, separators=(",", ":")), flush=True)


@dataclass(frozen=True)
class GuardResult:
    status: str
    returncode: int | None
    elapsed_seconds: float
    peak_process_tree_rss_bytes: int
    timeout_seconds: float
    memory_limit_bytes: int
    stage_events: list[dict]
    stdout_log: str
    telemetry_file: str


def _tree_rss(pid: int) -> int:
    try:
        root = psutil.Process(pid)
        processes = [root, *root.children(recursive=True)]
        total = 0
        for process in processes:
            try:
                total += process.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return total
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return 0


def _terminate_tree(pid: int, grace_seconds: float = 1.0) -> None:
    try:
        root = psutil.Process(pid)
        children = root.children(recursive=True)
        for proc in reversed(children):
            try:
                proc.terminate()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        try:
            root.terminate()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
        _gone, alive = psutil.wait_procs([*children, root], timeout=grace_seconds)
        for proc in alive:
            try:
                proc.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass


def run_guarded(command: Sequence[str], *, cwd: str | Path, stdout_log: str | Path,
                telemetry_file: str | Path, timeout_seconds: float,
                memory_limit_mb: float, poll_seconds: float = 0.25) -> GuardResult:
    """Run one child command with timeout, process-tree RSS limit and telemetry.

    Log and telemetry targets are exclusive-create. The command is never retried.
    ``stdout`` lines beginning with ``[QFL_STAGE] `` are parsed into timed events.
    """
    if not command or timeout_seconds <= 0 or memory_limit_mb <= 0 or poll_seconds <= 0:
        raise ValueError("command and all resource limits must be positive")
    log_path, telemetry_path = Path(stdout_log), Path(telemetry_file)
    if not log_path.parent.is_dir() or not telemetry_path.parent.is_dir():
        raise FileNotFoundError("Guard output parents must already exist")
    if log_path.exists() or telemetry_path.exists():
        raise FileExistsError("Guard refuses to overwrite logs or telemetry")
    memory_limit = int(memory_limit_mb * 1024 * 1024)
    started = time.monotonic()
    events: list[dict] = []
    lines: queue.Queue[str | None] = queue.Queue()
    status = "FAILED"
    proc = None
    peak_rss = 0
    try:
        proc = subprocess.Popen(list(command), cwd=str(cwd), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                errors="replace", bufsize=1,
                                creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0))
        assert proc.stdout is not None

        def read_output():
            for line in proc.stdout:
                lines.put(line)
            lines.put(None)

        reader = threading.Thread(target=read_output, daemon=True)
        reader.start()
        with log_path.open("x", encoding="utf-8", newline="\n") as log:
            reason = None
            eof = False
            while proc.poll() is None:
                elapsed = time.monotonic() - started
                rss = _tree_rss(proc.pid)
                peak_rss = max(peak_rss, rss)
                if rss > memory_limit:
                    reason = "MEMORY_LIMIT"
                elif elapsed > timeout_seconds:
                    reason = "TIMEOUT"
                while True:
                    try:
                        line = lines.get_nowait()
                    except queue.Empty:
                        break
                    if line is None:
                        eof = True
                        continue
                    if line.startswith(STAGE_PREFIX):
                        raw = line[len(STAGE_PREFIX):].strip()
                        try:
                            event = json.loads(raw)
                            event["elapsed_seconds"] = time.monotonic() - started
                            events.append(event)
                        except json.JSONDecodeError:
                            log.write(f"[invalid-stage-event] {raw}\n")
                    else:
                        log.write(line if line.endswith("\n") else line + "\n")
                    log.flush()
                if reason:
                    _terminate_tree(proc.pid)
                    status = reason
                    break
                time.sleep(poll_seconds)
            proc.wait()
            if status not in ("TIMEOUT", "MEMORY_LIMIT"):
                status = "COMPLETED" if proc.returncode == 0 else "FAILED"
            # Drain stdout after process exit.
            while not eof or not lines.empty():
                try:
                    line = lines.get(timeout=0.1)
                except queue.Empty:
                    if not reader.is_alive():
                        break
                    continue
                if line is None:
                    eof = True
                    continue
                if line.startswith(STAGE_PREFIX):
                    try:
                        event = json.loads(line[len(STAGE_PREFIX):].strip())
                        event["elapsed_seconds"] = time.monotonic() - started
                        events.append(event)
                    except json.JSONDecodeError:
                        log.write("[invalid-stage-event] " + line[len(STAGE_PREFIX):])
                else:
                    log.write(line if line.endswith("\n") else line + "\n")
                log.flush()
        reader.join(timeout=1.0)
    except Exception:
        if proc is not None and proc.poll() is None:
            _terminate_tree(proc.pid)
        raise
    elapsed = time.monotonic() - started
    result = GuardResult(status=status, returncode=proc.returncode if proc else None,
                         elapsed_seconds=elapsed, peak_process_tree_rss_bytes=peak_rss,
                         timeout_seconds=float(timeout_seconds), memory_limit_bytes=memory_limit,
                         stage_events=events, stdout_log=str(log_path),
                         telemetry_file=str(telemetry_path))
    telemetry_path.write_text(json.dumps(asdict(result), indent=2), encoding="utf-8")
    return result


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
