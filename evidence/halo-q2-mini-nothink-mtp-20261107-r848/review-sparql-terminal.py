# SPDX-License-Identifier: MIT
"""Reconcile original task artifacts without running or modifying the query."""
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
task = receipt["selected_terminal_task"]
assert task["task"] == "sparql-university" and task["passed"] is False
assert task["rewards"] == {"reward": 0.0} and task["exception_info"] is None
trial = next((root / "original").glob("sparql-university__*"))
native = json.loads((trial / "result.json").read_bytes())
assert hashlib.sha256((trial / "result.json").read_bytes()).hexdigest() == task["result_sha256"]
assert native["exception_info"] is None and native["verifier_result"]["rewards"] == task["rewards"]
wall = (datetime.datetime.fromisoformat(native["finished_at"]) -
        datetime.datetime.fromisoformat(native["started_at"])).total_seconds()
assert wall == task["diagnostics"]["task_wall_seconds"]
ctrf = json.loads((trial / "verifier/ctrf.json").read_bytes())["results"]
tests = ctrf["tests"]
assert ctrf["summary"]["tests"] == len(tests) == 3
assert ctrf["summary"]["passed"] == 2 and ctrf["summary"]["failed"] == 1
assert ctrf["summary"]["skipped"] == ctrf["summary"]["pending"] == 0
failed = [test for test in tests if test["status"] == "failed"]
assert len(failed) == 1 and failed[0]["name"].endswith("::test_sparql_query_results")
trace = failed[0]["trace"]
got = ast.literal_eval(re.search(r"(?m)^E[^\S\n]+Got:[^\S\n]*(\{[^\n]+\})$", trace).group(1))
expected = ast.literal_eval(re.search(r"(?m)^E[^\S\n]+Expected:[^\S\n]*(\{[^\n]+\})$", trace).group(1))
def countries(rows):
    return {name: set(country.strip() for country in values.split(",")) for name, values in sorted(rows)}
got_countries, expected_countries = countries(got), countries(expected)
assert got_countries.keys() == expected_countries.keys()
missing = {name: sorted(expected_countries[name] - got_countries[name]) for name in expected_countries
           if expected_countries[name] - got_countries[name]}
trajectory = json.loads((trial / "agent/trajectory.json").read_bytes())
user = next(step["message"] for step in trajectory["steps"] if step.get("source") == "user")
assert "lists all countries where the professor currently works in" in user
cat_steps = [step for step in trajectory["steps"] if any(
    call.get("arguments", {}).get("keystrokes") == "cat /app/solution.sparql\n"
    for call in step.get("tool_calls") or [])]
assert cat_steps
content = "\n".join(result.get("content", "") for result in
                    (cat_steps[-1].get("observation") or {}).get("results", []))
start = content.index("PREFIX uni:")
end = re.search(r"\nroot@[^\n]*#", content[start:])
assert end
query = content[start:start + end.start()]
filter_text = re.search(r"FILTER\s*\(\?country\s+IN\s*\((.*?)\)\s*\)", query, re.S).group(1)
allowed = set(re.findall(r'"([A-Z]{2})"', filter_text))
assert len(allowed) == 27 and "US" not in allowed and "CH" not in allowed
assert "GROUP_CONCAT(DISTINCT ?country;" in query
assert missing == {"Giorgos Stamou": ["US"], "Alex Dimakis": ["CH", "US"]}
run = longest = agent_turns = 0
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
stdout = (trial / "verifier/test-stdout.txt").read_text()
warnings = re.search(r"(\d+) warnings in", stdout)
review = {
    "schema": "synapse-lie.original-mini-sparql-review.v1",
    "artifact_hashes_verified": len(receipt["files"]),
    "original_reward": task["rewards"], "original_exception": None,
    "original_wall_seconds": wall, "original_runner_exit": task["runner_exit"],
    "native_verifier_summary": ctrf["summary"],
    "native_tests": [{key: test[key] for key in ("name", "status", "duration")} for test in tests],
    "native_result_countries": {name: sorted(values) for name, values in got_countries.items()},
    "native_expected_countries": {name: sorted(values) for name, values in expected_countries.items()},
    "missing_countries": missing, "recorded_cat_step": cat_steps[-1]["step_id"],
    "recorded_query_text_sha256": hashlib.sha256(query.encode()).hexdigest(),
    "recorded_query_span": {"start": start, "end_exclusive": start + end.start(),
                            "scope": "Native combined observation text; exclude the newline introducing the final shell prompt."},
    "actual_container_query_file_hash_captured": False,
    "source_observation": "Recorded query filters the aggregated ?country to EU codes; required and native expected country lists also contain US/CH.",
    "SPARQL_query_executed_by_review": False, "original_task_or_verifier_changed": False,
    "recorded_dependency_warning_count": int(warnings.group(1)) if warnings else None,
    "agent_turns": agent_turns, "longest_exact_consecutive_message_and_full_call_run": longest,
    "normalization": "Preserve native step boundaries; remove only generated tool_call_id fields.",
    "semantic_loop_absence_proven": False, "kernel_KV_MTP_or_sampling_root_cause_proven": False,
    "reasoning_tokens": task["diagnostics"]["reasoning_tokens"], "MTP": task["diagnostics"]["mtp"],
    "application_phase_counters": task["diagnostics"]["canonical_phase_deltas"],
    "canonical_fixed_prompt_throughput": False, "new_GPU_scope": False, "full_suite_complete": False,
    "inputs": {entry["path"]: entry["sha256"] for entry in receipt["files"]},
    "partial_receipt_sha256": hashlib.sha256(receipt_path.read_bytes()).hexdigest(),
    "reviewer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
}
with (root / "sparql-reconciliation.json").open("x") as out:
    json.dump(review, out, indent=2)
    out.write("\n")
print(json.dumps(review, indent=2))
