# SPDX-License-Identifier: MIT
"""Check the two disputed R1314 replies against the original Mini records."""
import json
from pathlib import Path
import struct
import subprocess
import tempfile

from audit_mini_close_replays import CATALOG, DECODER, audited_stage, decode
from audit_mini_early_reasoning_budget import EVIDENCE, REPORTS, archived_tools, read, require, sha
from audit_mini_history_actions import cython_test_evidence


PLAN = "f0b977e49a30a3f82bf18a6eb248e541962c18e2344762a93aa802c5da668549"
FAILED_TEST = "tests/test_spacecurve.py::test_reconstructed_space_curve"


def raw_prompt(ids, model_size):
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        path = root / "ids.json"
        path.write_text(json.dumps(ids))
        result = subprocess.check_output([DECODER, CATALOG, str(model_size), path, root / "prompt"], timeout=45)
        raw = (root / "prompt.raw").read_bytes()
        meta = json.loads(result)
        require(len(ids) == meta["physical_output_tokens"] and len(raw) == meta["raw_bytes"], "prompt decode")
        return raw.decode("utf-8")


def compare_cython_trials(cohort, reader):
    task = "build-cython-ext"
    row, = (r for r in cohort["rows"] if r["task"] == task)
    folder = EVIDENCE / row["source"]
    stage = folder / folder.name
    turns = reader(folder, task, row["receipt_sha256"], row["native"]["replies"])
    witness, _, checked = turns[35]
    prompt = checked(witness.with_suffix('').with_suffix('.prompt.json'))
    generated = checked(witness.with_suffix('').with_suffix('.output.json'))
    receipt, = (stage / "q2/benchmark/jobs").glob("*-" + task + "/*__*/result.json")
    steps = [s for s in checked(receipt.parent / "agent/trajectory.json")["steps"] if s["source"] == "agent"]
    tests = checked(receipt.parent / "verifier/ctrf.json")["results"]["tests"]
    test, = (t for t in tests if t["name"].endswith("::test_pyknotid_repository_tests"))
    hashes = read(stage / "strong-closure.json")["artifact_hashes"]
    taskdir = stage / "q2/benchmark/tasks" / task
    instruction, verifier = taskdir / "instruction.md", taskdir / "tests/test_outputs.py"
    for path in (instruction, verifier):
        require(sha(path) == hashes[str(path.relative_to(stage))], "original task files")
    require(all(name in instruction.read_text() and name in verifier.read_text()
                for name in ("test_random_curves.py", "test_catalogue.py")), "native exclusions")
    require(test["status"] == "passed" and len(tests) == 11 and all(t["status"] == "passed" for t in tests),
            "original task verification")
    state = cython_test_evidence(steps, 36)
    before = state["last_report_before"]["turn"]
    require(any(FAILED_TEST in r["content"] for r in steps[before - 1]["observation"]["results"]), "native failure")
    published = read(REPORTS / "mini-gufo-first-effort-and-parser-2026-11-19.json")
    reference, = (r["gufo"] for r in published["rows"] if r["task"] == task)
    transcript = EVIDENCE / "mini-regex-reasoning-history-20261119-r1261/published-first-inputs/build-cython-ext.json"
    require(sha(transcript) == reference["public_transcript_sha256"] and reference["passed"], "public original")
    gufo = [s for s in read(transcript)["steps"] if s["source"] == "agent"]
    def observed(turn):
        return "\n".join(r["content"] for r in gufo[turn - 1]["observation"]["results"])
    require(all(s in observed(29) for s in (FAILED_TEST, "KeyError: 'pos'", "1 failed, 17 passed")) and
            any("planarity==0.6" in c["arguments"]["keystrokes"] for c in gufo[33]["tool_calls"]) and
            "18 passed" in observed(35), "public failure and recovery")
    return (prompt, generated), dict(lie=state, verified_tests_passed=len(tests), verifier_check=test["name"],
                        instruction_sha256=sha(instruction), verifier_sha256=sha(verifier),
                        original_lie_seconds=row["wall_s"], original_gufo_seconds=reference["wall_s"],
                        gufo=dict(failure_turn=29, dependency_pin_turn=34, first_passing_rerun_turn=35,
                                  source_sha256=sha(transcript)), failing_test=FAILED_TEST)


def sqlite_syntax(answer, parser):
    text = answer.decode("utf-8")
    require(parser.parse_response(text).error, "original SQLite reply must be rejected")
    phrase = '"Enable coverage testing using gcov"'
    start = text.index(phrase)
    require(text.count(phrase) == 1, "quoted configure help")
    try:
        json.loads(text)
    except json.JSONDecodeError as e:
        error = dict(offset=e.pos, line=e.lineno, column=e.colno, reason=e.msg)
    else:
        raise ValueError("expected a JSON syntax error")
    # Preserve every model byte and insert only a backslash before each quote.
    escaped = text[:start] + json.dumps(phrase)[1:-1] + text[start + len(phrase):]
    parsed = parser.parse_response(escaped)
    require(len(escaped) == len(text) + 2 and json.loads(escaped)["analysis"].count(phrase) == 1 and
            not parsed.error and len(parsed.commands) == 1 and not parsed.is_task_complete, "offline syntax control")
    return dict(original_visible_bytes=len(answer), original_error_in_untrimmed_text=error,
                quote_offsets_in_untrimmed_text=[start, start+len(phrase)-1], field="analysis",
                offline_inserted_backslashes=2, offline_parser_accepted=True, offline_commands=1)


def audit():
    stage, _ = audited_stage(EVIDENCE / "mini-history-cold-continuation-20261121-r1314", PLAN)
    plan = read(stage / "plan.json")
    size = plan["model_assets"]["qwen"]["stat"]["bytes"]
    tools = read(REPORTS / "mini-original-empty-close-2026-11-21.json")
    require(sha(CATALOG) == tools["tokenizer_catalog_sha256"] and sha(DECODER) == tools["decoder_sha256"],
            "original tokenizer metadata and decoder")
    reader, _, parser = archived_tools()
    cohort = read(REPORTS / "mini-selected-medium-core19-2026-11-19.json")
    (original, historical_reasoning), cython = compare_cython_trials(cohort, reader)
    prompts = {}
    sqlite = None
    for name, case in zip(plan["runs"], plan["cases"], strict=True):
        if case["task"] == "nginx" or (case["task"] == "sqlite" and case["arm"] == "preserve"):
            continue
        inputs = read(stage / case["file"])
        ids = [i for i, in struct.iter_unpack("<i", (stage / "capture" / name / "continuation-output.i32").read_bytes())]
        answer, _, _ = decode(inputs["prefix_ids"] + ids, size)
        if case["task"] == "sqlite":
            sqlite = sqlite_syntax(answer, parser)
            continue
        require(inputs["prefix_ids"] == historical_reasoning, "recorded Cython response prefix")
        _, thought, _ = decode(historical_reasoning, size)
        require(b"The task appears to be complete." in thought and b"mark it as done" in thought,
                "completion judgement already present in the historical prefix")
        prompt_ids = inputs["prompt_ids"]
        text = raw_prompt(prompt_ids, size)
        require(all(marker in text for marker in (FAILED_TEST, "KeyError: 'pos'", "1 failed, 17 passed",
                    "y = data['pos']", "test_random_curves.py", "test_catalogue.py")) and "18 passed" not in text,
                "actual GPU input must contain the failure and no later passing summary")
        prompts[case["arm"]] = dict(tokens=len(prompt_ids), case_sha256=case["sha256"], contains_failure=True)
        if case["arm"] == "preserve":
            require(prompt_ids == original and not answer.strip(), "exact original input and empty control")
        else:
            parsed = parser.parse_response(answer.decode())
            require(not parsed.error and parsed.is_task_complete and not parsed.commands and
                    "planarity API" in json.loads(answer)["analysis"], "unsupported completion")
    require(set(prompts) == {"discard", "preserve"} and sqlite is not None, "paired inputs")
    cython.update(prompts=prompts, historical_reasoning_tokens=len(historical_reasoning),
                  historical_prefix_already_proposed_completion=True, discarded_history_claimed_task_complete=True,
                  discarded_history_command_count=0)
    return dict(plan_sha256=PLAN, cython=cython, sqlite=sqlite, commands_executed=0, new_scored_trials=0)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
