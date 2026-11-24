# SPDX-License-Identifier: MIT
"""Reconcile original timing records; execute neither model nor task commands."""
import ast
import datetime
import hashlib
import json
import math
from pathlib import Path
import sys

root = Path(sys.argv[1]).resolve()
receipt_path = root / "partial-read-receipt.json"
receipt = json.loads(receipt_path.read_bytes())
assert receipt["actual_exit_code"] == 0 and receipt["read_only"] is True
assert hashlib.sha256(receipt["reader_source"].encode()).hexdigest() == receipt["reader_source_sha256"]
for entry in receipt["files"]:
    path = root / "original" / entry["path"]
    raw = path.read_bytes()
    assert path.resolve().is_relative_to((root / "original").resolve())
    assert len(raw) == entry["bytes"] and hashlib.sha256(raw).hexdigest() == entry["sha256"]
trial = next((root / "original").glob("build-cython-ext__*"))
native = json.loads((trial / "result.json").read_bytes())
task = receipt["selected_terminal_task"]
assert native["task_name"] == "terminal-bench/build-cython-ext"
assert task["passed"] is True and task["exception_info"] is native["exception_info"] is None
assert task["rewards"] == native["verifier_result"]["rewards"] == {"reward": 1.0}
assert hashlib.sha256((trial / "result.json").read_bytes()).hexdigest() == task["result_sha256"]
def elapsed(row):
    start, finish = (datetime.datetime.fromisoformat(row[key]) for key in ("started_at", "finished_at"))
    assert start.tzinfo == finish.tzinfo
    return (finish - start).total_seconds()
wall = elapsed(native)
assert wall == task["diagnostics"]["task_wall_seconds"]
agent_seconds = elapsed(native["agent_execution"])
metadata = native["agent_result"]["metadata"]
api_times = metadata["api_request_times_msec"]
assert all(type(value) in (int, float) and math.isfinite(value) and value > 0 for value in api_times)
api_seconds = math.fsum(api_times) / 1000
trajectory = json.loads((trial / "agent/trajectory.json").read_bytes())
agents = [step for step in trajectory["steps"] if step.get("source") == "agent"]
assert metadata["n_episodes"] == len(api_times) == len(agents) == 40
assert metadata["summarization_count"] == 0
assert 0 < api_seconds <= agent_seconds <= wall
durations = [call["arguments"]["duration"] for step in agents for call in step.get("tool_calls") or []
             if call.get("function_name") == "bash_command"]
assert all(type(value) in (int, float) and math.isfinite(value) and value >= 0 for value in durations)
phases = task["diagnostics"]["canonical_phase_deltas"]
assert all(phase["failed_calls"] == 0 for phase in phases.values())
core_seconds = sum(phase["duration_ns"] for phase in phases.values()) / 1e9
assert 0 < core_seconds <= api_seconds
source_path = Path(__file__).resolve().parent / "context-protocol-reference/original/harbor/agents/terminus_2/terminus_2.py"
source = source_path.read_bytes()
assert hashlib.sha256(source).hexdigest() == "c6b72b8c6289809b2ff3a3009b8f118fa1edb1da205f48d0b56c6938a49cb12f"
functions = [node for node in ast.walk(ast.parse(source))
             if isinstance(node, ast.AsyncFunctionDef) and node.name == "_query_llm"]
assert len(functions) == 1
review = {
    "schema": "synapse-lie.original-mini-cython-time-reconciliation.v1",
    "artifact_hashes_verified": len(receipt["files"]),
    "original_reward": task["rewards"], "original_exception": None,
    "original_task_wall_seconds": wall, "original_runner_exit": task["runner_exit"],
    "native_agent_execution_seconds": agent_seconds,
    "native_recorded_API_calls": len(api_times), "native_agent_episodes": metadata["n_episodes"],
    "native_summarization_count": metadata["summarization_count"],
    "native_recorded_API_seconds": api_seconds,
    "native_recorded_API_fraction_of_agent_seconds": api_seconds / agent_seconds,
    "native_agent_seconds_outside_recorded_API_intervals": agent_seconds - api_seconds,
    "native_task_seconds_outside_agent_phase": wall - agent_seconds,
    "agent_time_closure_seconds": agent_seconds - api_seconds - (agent_seconds - api_seconds),
    "task_time_closure_seconds": wall - agent_seconds - (wall - agent_seconds),
    "API_timer_scope": "Original _query_llm records successful awaited Chat calls with time.time; not kernel timings or proof of all attempted requests.",
    "unassigned_remainder_scope": "Outside measured successful API intervals; may include command execution/waits, terminal I/O, bookkeeping or unrecorded retry intervals. Not GPU idle or harness-defect evidence.",
    "native_bash_command_count": len(durations),
    "sum_requested_command_durations_seconds": math.fsum(durations),
    "requested_command_durations_are_measured_wall_times": False,
    "application_core_phase_seconds": core_seconds,
    "application_core_phase_measurements": phases,
    "application_core_phase_scope": "Per-task server counter differences; separate timing source, not canonical fixed-prompt throughput or a hardware utilization measurement.",
    "reasoning_tokens": task["diagnostics"]["reasoning_tokens"], "MTP": task["diagnostics"]["mtp"],
    "harness_or_solution_patched": False, "task_commands_executed_by_review": False,
    "new_model_request": False, "new_GPU_scope": False, "full_suite_complete": False,
    "native_phase_timestamps": {key: native[key] for key in ("environment_setup", "agent_setup", "agent_execution", "verifier")},
    "API_timing_source_sha256": hashlib.sha256(source).hexdigest(),
    "API_timing_function_AST_sha256": hashlib.sha256(ast.dump(functions[0], include_attributes=False).encode()).hexdigest(),
    "inputs": {entry["path"]: entry["sha256"] for entry in receipt["files"]},
    "receipt_sha256": hashlib.sha256(receipt_path.read_bytes()).hexdigest(),
    "reviewer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}
with (root / "cython-timing-reconciliation.json").open("x") as out:
    json.dump(review, out, indent=2)
    out.write("\n")
print(json.dumps(review, indent=2))
