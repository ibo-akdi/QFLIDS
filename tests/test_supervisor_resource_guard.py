import json
from pathlib import Path
import sys

from SUPERVISOR_EXTENDED_VALIDATION.resource_guard import run_guarded


def test_guard_captures_synthetic_stage_events_and_exit(tmp_path):
    log = tmp_path / "success.log"
    telemetry = tmp_path / "success.json"
    code = ("from SUPERVISOR_EXTENDED_VALIDATION.resource_guard import emit_stage; "
            "emit_stage('synthetic_stage','start'); emit_stage('synthetic_stage','complete'); print('ok')")
    result = run_guarded([sys.executable, "-c", code], cwd=Path.cwd(), stdout_log=log,
                         telemetry_file=telemetry, timeout_seconds=10,
                         memory_limit_mb=512, poll_seconds=0.05)
    assert result.status == "COMPLETED"
    saved = json.loads(telemetry.read_text(encoding="utf-8"))
    assert [x["event"] for x in saved["stage_events"]] == ["start", "complete"]
    assert result.peak_process_tree_rss_bytes > 0
    assert "ok" in log.read_text(encoding="utf-8")


def test_guard_terminates_synthetic_timeout(tmp_path):
    result = run_guarded([sys.executable, "-c", "import time; time.sleep(10)"],
                         cwd=Path.cwd(), stdout_log=tmp_path / "timeout.log",
                         telemetry_file=tmp_path / "timeout.json", timeout_seconds=0.2,
                         memory_limit_mb=512, poll_seconds=0.05)
    assert result.status == "TIMEOUT"


def test_guard_terminates_synthetic_memory_limit(tmp_path):
    result = run_guarded([sys.executable, "-c", "import time; time.sleep(10)"],
                         cwd=Path.cwd(), stdout_log=tmp_path / "memory.log",
                         telemetry_file=tmp_path / "memory.json", timeout_seconds=10,
                         memory_limit_mb=0.001, poll_seconds=0.05)
    assert result.status == "MEMORY_LIMIT"


def test_guard_refuses_existing_outputs(tmp_path):
    log = tmp_path / "existing.log"
    log.write_text("preserve", encoding="utf-8")
    try:
        run_guarded([sys.executable, "-c", "print('x')"], cwd=Path.cwd(),
                    stdout_log=log, telemetry_file=tmp_path / "existing.json",
                    timeout_seconds=1, memory_limit_mb=64)
    except FileExistsError:
        pass
    else:
        raise AssertionError("existing output must be refused")
    assert log.read_text(encoding="utf-8") == "preserve"
