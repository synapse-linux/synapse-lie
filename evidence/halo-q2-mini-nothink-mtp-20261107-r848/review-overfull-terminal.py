# SPDX-License-Identifier: MIT
"""Inspect original task evidence without compiling TeX or changing text."""
import ast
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
trial = next((root / "original").glob("overfull-hbox__*"))
native = json.loads((trial / "result.json").read_bytes())
task = receipt["selected_terminal_task"]
assert native["task_name"] == "terminal-bench/overfull-hbox" and task["passed"] is False
assert task["rewards"] == native["verifier_result"]["rewards"] == {"reward": 0.0}
assert task["exception_info"] is native["exception_info"] is None
assert hashlib.sha256((trial / "result.json").read_bytes()).hexdigest() == task["result_sha256"]
wall = (datetime.datetime.fromisoformat(native["finished_at"]) -
        datetime.datetime.fromisoformat(native["started_at"])).total_seconds()
assert wall == task["diagnostics"]["task_wall_seconds"]
ctrf = json.loads((trial / "verifier/ctrf.json").read_bytes())["results"]
assert ctrf["summary"]["tests"] == len(ctrf["tests"]) == 4
assert ctrf["summary"]["passed"] == 3 and ctrf["summary"]["failed"] == 1
assert ctrf["summary"]["skipped"] == ctrf["summary"]["pending"] == 0
failed = [test for test in ctrf["tests"] if test["status"] == "failed"]
assert len(failed) == 1 and failed[0]["name"].endswith("::test_input_file_matches")
trace = failed[0]["trace"]
assert "modified input.tex must only modify words in synonyms.txt" in trace
assert "'natures' == 'traits'" in trace
match = re.search(r"'traits' in (\{[^}\n]+\})", trace)
assert match
family = sorted(ast.literal_eval(match[1]))
assert "natures" in family and "traits" not in family
trajectory = json.loads((trial / "agent/trajectory.json").read_bytes())
agent_turns = longest = run = warning_turns = 0
previous = None
for step in trajectory["steps"]:
    if step.get("source") != "agent":
        run = 0
        previous = None
        continue
    agent_turns += 1
    calls = [{key: value for key, value in call.items() if key != "tool_call_id"}
             for call in step.get("tool_calls") or []]
    identity = json.dumps({"message": step.get("message"), "calls": calls}, sort_keys=True)
    run = run + 1 if identity == previous else 1
    longest = max(longest, run)
    previous = identity
    warning_turns += any("Extra text detected before JSON object" in result.get("content", "")
                         for result in (step.get("observation") or {}).get("results", []))
review = {
    "schema": "synapse-lie.original-mini-overfull-review.v1",
    "artifact_hashes_verified": len(receipt["files"]),
    "original_reward": task["rewards"], "original_exception": None,
    "original_wall_seconds": wall, "original_runner_exit": task["runner_exit"],
    "native_verifier_summary": ctrf["summary"],
    "native_tests": [{key: test[key] for key in ("name", "status", "duration")} for test in ctrf["tests"]],
    "native_disallowed_substitution": {"from": "natures", "to": "traits",
                                        "allowed_family_from_native_trace": family},
    "task_or_synonyms_file_patched": False, "TeX_or_generated_commands_executed_by_review": False,
    "agent_turns": agent_turns, "longest_exact_message_and_complete_call_run": longest,
    "turns_with_observed_extra_text_warning": warning_turns,
    "normalization": "Preserve native step boundaries; remove only generated tool_call_id fields.",
    "semantic_loop_absence_proven": False, "kernel_KV_MTP_template_or_sampling_root_cause_proven": False,
    "reasoning_tokens": task["diagnostics"]["reasoning_tokens"], "MTP": task["diagnostics"]["mtp"],
    "application_phase_counters": task["diagnostics"]["canonical_phase_deltas"],
    "canonical_fixed_prompt_throughput": False, "new_GPU_scope": False, "full_suite_complete": False,
    "inputs": {entry["path"]: entry["sha256"] for entry in receipt["files"]},
    "receipt_sha256": hashlib.sha256(receipt_path.read_bytes()).hexdigest(),
    "reviewer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}
with (root / "overfull-reconciliation.json").open("x") as out:
    json.dump(review, out, indent=2)
    out.write("\n")
print(json.dumps(review, indent=2))
