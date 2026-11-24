# SPDX-License-Identifier: MIT
"""Read original ELF-task artifacts; execute neither commands nor submitted JS."""
import datetime
import hashlib
import json
from pathlib import Path
import re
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
trial = next((root / "original").glob("extract-elf__*"))
native = json.loads((trial / "result.json").read_bytes())
task = receipt["selected_terminal_task"]
assert native["task_name"] == "terminal-bench/extract-elf" and task["passed"] is False
assert task["exception_info"] is native["exception_info"] is None
assert task["rewards"] == native["verifier_result"]["rewards"] == {"reward": 0.0}
assert hashlib.sha256((trial / "result.json").read_bytes()).hexdigest() == task["result_sha256"]
wall = (datetime.datetime.fromisoformat(native["finished_at"]) -
        datetime.datetime.fromisoformat(native["started_at"])).total_seconds()
assert wall == task["diagnostics"]["task_wall_seconds"]
ctrf = json.loads((trial / "verifier/ctrf.json").read_bytes())["results"]
assert ctrf["summary"]["tests"] == len(ctrf["tests"]) == 2
assert ctrf["summary"]["passed"] == ctrf["summary"]["failed"] == 1
assert ctrf["summary"]["skipped"] == ctrf["summary"]["pending"] == 0
failed = [test for test in ctrf["tests"] if test["status"] == "failed"]
assert len(failed) == 1 and failed[0]["name"].endswith("::test_output_matches_reference")
match = re.search(r"(?m)^E[^\S\n]+AssertionError: Only found ([0-9.]+)% of expected values \(required: ([0-9]+)%\)$",
                  failed[0]["trace"])
assert match and float(match[1]) == 0.0 and int(match[2]) == 75
trajectory = json.loads((trial / "agent/trajectory.json").read_bytes())
agents = []
run = []
longest = []
previous = None
for step in trajectory["steps"]:
    if step.get("source") != "agent":
        run = []
        previous = None
        continue
    agents.append(step)
    calls = [{key: value for key, value in call.items() if key != "tool_call_id"}
             for call in step.get("tool_calls") or []]
    key = json.dumps({"message": step.get("message"), "calls": calls}, sort_keys=True)
    run = run + [step] if key == previous else [step]
    previous = key
    if len(run) > len(longest):
        longest = run.copy()
def results(step):
    return (step.get("observation") or {}).get("results", [])
warning = "Extra text detected before JSON object"
warning_steps = [step["step_id"] for step in agents
                 if any(warning in result.get("content", "") for result in results(step))]
linked = sum(len(step.get("tool_calls") or []) == 1 and len(results(step)) == 1 and
             bool(results(step)[0].get("content")) and
             step["tool_calls"][0]["tool_call_id"] == results(step)[0].get("source_call_id")
             for step in longest)
prefix = "cat > /app/extract.js <<'EOF'\n"
writes = [(step["step_id"], call["arguments"]["keystrokes"]) for step in agents
          for call in step.get("tool_calls") or []
          if call.get("arguments", {}).get("keystrokes", "").startswith(prefix)]
assert writes and writes[-1][1].endswith("EOF\n")
body = writes[-1][1][len(prefix):-len("EOF\n")]
assert body.endswith("\n") and "const BASE = 0x400000" in body
assert "buf.readUInt32LE(off)" in body and "const addr = BASE + off" in body
review = {
    "schema": "synapse-lie.original-mini-extract-review.v1",
    "artifact_hashes_verified": len(receipt["files"]),
    "original_reward": task["rewards"], "original_exception": None,
    "original_wall_seconds": wall, "original_runner_exit": task["runner_exit"],
    "native_verifier_summary": ctrf["summary"],
    "native_tests": [{key: test[key] for key in ("name", "status", "duration")} for test in ctrf["tests"]],
    "native_reported_expected_value_coverage_percent": float(match[1]),
    "native_required_coverage_percent": int(match[2]),
    "agent_turns": len(agents),
    "longest_identical_message_and_complete_command_run": {
        "turns": len(longest), "first_step": longest[0]["step_id"], "last_step": longest[-1]["step_id"],
        "first_metrics": longest[0].get("metrics"), "last_metrics": longest[-1].get("metrics"),
        "turns_with_single_command_and_exact_nonempty_observation_link": linked,
        "turns_with_recorded_extra_text_warning": sum(any(warning in result.get("content", "")
                                                         for result in results(step)) for step in longest),
    },
    "normalization": "Preserve all native step ordering/boundaries; remove only generated tool_call_id fields.",
    "agent_turns_with_recorded_extra_text_warning": len(warning_steps),
    "warning_scope": "Native observations mention tolerated extra text before JSON; not a count of rejected HTTP requests.",
    "last_recorded_heredoc": {"step_id": writes[-1][0], "bytes": len(body.encode()),
                              "recorded_heredoc_body_sha256": hashlib.sha256(body.encode()).hexdigest(),
                              "actual_container_file_hash_captured": False},
    "source_observation": "The recorded latest JS heredoc maps successive raw-file uint32LE words to fixed BASE+file offset; the original verifier independently reports 0% expected-value coverage.",
    "observed_loop_followed_by_submission": writes[-1][0] > longest[-1]["step_id"],
    "loop_kernel_KV_MTP_template_or_sampling_root_cause_proven": False,
    "harness_or_solution_patched": False, "submitted_JS_executed_by_review": False,
    "new_model_request": False, "new_GPU_scope": False, "full_suite_complete": False,
    "reasoning_tokens": task["diagnostics"]["reasoning_tokens"], "MTP": task["diagnostics"]["mtp"],
    "application_phase_counters": task["diagnostics"]["canonical_phase_deltas"],
    "canonical_fixed_prompt_throughput": False,
    "inputs": {entry["path"]: entry["sha256"] for entry in receipt["files"]},
    "receipt_sha256": hashlib.sha256(receipt_path.read_bytes()).hexdigest(),
    "reviewer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}
with (root / "extract-reconciliation.json").open("x") as out:
    json.dump(review, out, indent=2)
    out.write("\n")
print(json.dumps(review, indent=2))
