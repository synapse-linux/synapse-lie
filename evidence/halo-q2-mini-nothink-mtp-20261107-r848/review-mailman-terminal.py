# SPDX-License-Identifier: MIT
"""Read and reconcile original terminal artifacts; never execute a solution."""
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
assert not receipt["new_task"] and not receipt["full_suite_collected"]
assert hashlib.sha256(receipt["reader_source"].encode()).hexdigest() == receipt["reader_source_sha256"]
for entry in receipt["files"]:
    relative = Path(entry["path"])
    assert not relative.is_absolute() and ".." not in relative.parts
    path = root / "original" / relative
    raw = path.read_bytes()
    assert len(raw) == entry["bytes"]
    assert hashlib.sha256(raw).hexdigest() == entry["sha256"]
task = receipt["selected_terminal_task"]
assert task["task"] == "mailman" and task["passed"] is False
result_path = next((root / "original").glob("*__*/result.json"))
trajectory_path = next((root / "original").glob("*__*/agent/trajectory.json"))
native = json.loads(result_path.read_bytes())
assert native["task_name"] == "terminal-bench/mailman"
assert hashlib.sha256(result_path.read_bytes()).hexdigest() == task["result_sha256"]
assert native["exception_info"] == task["exception_info"]
assert ((native.get("verifier_result") or {}).get("rewards") or {}) == task["rewards"] == {}
assert task["exception_info"]["exception_type"] == "BadRequestError"
assert "context_budget_exceeded" in task["exception_info"]["exception_message"]
start, finish = (datetime.datetime.fromisoformat(native[k]) for k in ("started_at", "finished_at"))
assert start.tzinfo == finish.tzinfo
wall = (finish - start).total_seconds()
assert wall == task["diagnostics"]["task_wall_seconds"]
payloads = []
for line in native["exception_info"]["exception_traceback"].splitlines():
    if "Error code: 400 - " in line:
        payloads.append(ast.literal_eval(line.split("Error code: 400 - ", 1)[1]))
expected = {"error": {"type": "invalid_request_error", "param": None,
                      "code": "invalid_request", "message": "context_budget_exceeded"}}
assert payloads and all(payload == expected for payload in payloads)
trajectory = json.loads(trajectory_path.read_bytes())
agent_turns = 0
run = []
longest = []
previous = None
for step in trajectory["steps"]:
    if step.get("source") != "agent":
        run = []
        previous = None
        continue
    agent_turns += 1
    calls = [{key: value for key, value in call.items() if key != "tool_call_id"}
             for call in step.get("tool_calls") or []]
    identity = hashlib.sha256(json.dumps({"message": step.get("message"), "calls": calls},
                                        sort_keys=True).encode()).hexdigest()
    run = run + [step] if identity == previous else [step]
    previous = identity
    if len(run) > len(longest):
        longest = run.copy()
assert longest
observations = [(step.get("observation") or {}).get("results", []) for step in longest]
phases = task["diagnostics"]["canonical_phase_deltas"]
recorded_ns = 0
for name, phase in phases.items():
    assert name in ("prefill", "decode") and phase["duration_ns"] > 0
    assert phase["failed_calls"] == 0
    assert math.isclose(phase["tokens"] * 1e9 / phase["duration_ns"],
                        phase["tokens_per_second"], rel_tol=1e-10)
    recorded_ns += phase["duration_ns"]
assert recorded_ns / 1e9 <= wall
review = {
    "schema": "synapse-lie.original-mini-mailman-review.v1",
    "artifact_hashes_verified": len(receipt["files"]),
    "original_reward": task["rewards"], "original_exception": task["exception_info"]["exception_type"],
    "original_task_wall_seconds": wall, "original_runner_exit": task["runner_exit"],
    "actual_HTTP_error_from_original_SDK_traceback": expected,
    "traceback_error_occurrences": len(payloads),
    "agent_turns": agent_turns,
    "longest_identical_message_and_complete_command_run": {
        "turns": len(longest), "first_step": longest[0]["step_id"], "last_step": longest[-1]["step_id"],
        "first_metrics": longest[0].get("metrics"), "last_metrics": longest[-1].get("metrics"),
        "turns_with_two_commands_and_one_nonempty_combined_observation": sum(
            len(step.get("tool_calls") or []) == 2 and len(results) == 1 and bool(results[0].get("content"))
            for step, results in zip(longest, observations)),
    },
    "normalization": "Preserve all native step ordering/boundaries; remove only generated tool_call_id fields.",
    "individual_call_ID_link_required_for_multi_command_batch": False,
    "reasoning_tokens": task["diagnostics"]["reasoning_tokens"], "MTP": task["diagnostics"]["mtp"],
    "application_phase_counters": phases,
    "recorded_core_phase_seconds": recorded_ns / 1e9,
    "wall_outside_recorded_core_phases_seconds": wall - recorded_ns / 1e9,
    "wall_attribution_scope": "Unassigned remainder; not GPU idle, CPU utilization or harness-defect evidence.",
    "canonical_fixed_prompt_throughput": False,
    "context_compatibility_fix_already_checked_locally": "525639a18; same exact error combination, not deployed in this frozen run.",
    "full_client_context_recovery_or_task_success_proven": False,
    "loop_root_cause_proven": False, "live_server_or_harness_changed": False,
    "generated_solution_executed_by_review": False, "new_GPU_scope": False,
    "full_suite_complete": False,
    "native_timestamps": {key: native[key] for key in ("started_at", "finished_at")},
    "timestamp_scope": "Elapsed time from the same native clock; retain raw timestamps without assigning an inferred timezone.",
    "inputs": {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
               for path in (receipt_path, result_path, trajectory_path)},
    "reviewer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}
target = root / "mailman-reconciliation.json"
with target.open("x") as out:
    json.dump(review, out, indent=2)
    out.write("\n")
print(json.dumps(review, indent=2))
