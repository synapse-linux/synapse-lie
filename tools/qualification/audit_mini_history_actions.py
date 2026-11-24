# SPDX-License-Identifier: MIT
"""Compare parsed actions with the next accepted turn in the original Mini trial."""
import argparse
import json
from pathlib import Path
import re
import struct

from audit_mini_close_replays import (
    CATALOG, CURRENT, CURRENT_PIN, DECODER, LOOP, PREVIOUS, PREVIOUS_PIN,
    TASKS, audited_stage, decode,
)
from audit_mini_early_reasoning_budget import EVIDENCE, REPORTS, archived_tools, read, require, sha
from mini_physical_boundary import physical_turn_evidence


def native_actions(steps, first):
    for index, step in enumerate(steps[first:], first + 1):
        calls = step.get("tool_calls") or []
        yield index, [(call["function_name"], call["arguments"]) for call in calls]


def cython_test_evidence(steps, empty_turn):
    """Read pytest's native terminal summaries on either side of the empty reply."""
    summary = re.compile(r"^=+ (?:(\d+) failed, )?(\d+) passed in [\d.]+s =+$", re.M)
    observations = ["\n".join(r["content"] for r in (s.get("observation") or {}).get("results", []))
                    for s in steps]
    suites = [(i, int(m[1] or 0), int(m[2])) for i, text in enumerate(observations, 1)
              for m in summary.finditer(text)]
    before = max(s for s in suites if s[0] < empty_turn)
    after = min(s for s in suites if s[0] > empty_turn)
    require("KeyError: 'pos'" in observations[before[0] - 1], "archived test failure")
    edit_turn = empty_turn + 1
    edit_command = steps[edit_turn - 1]["tool_calls"][0]["arguments"]["keystrokes"]
    require("open('pyknotid/representations/representation.py', 'w')" in edit_command and
            "python3 /tmp/fix_planarity.py" in edit_command and
            any(re.search(r"^338:\s*y = data\['pos'\]$", obs, re.M) for obs in observations[:empty_turn]) and
            re.search(r"^338:\s*y = data\['vertex_position'\]$", observations[edit_turn - 1], re.M),
            "original source edit and observed field change")
    require(before[1] > 0 and after[1] == 0 and sum(before[1:]) == after[2] and edit_turn < after[0],
            "original pytest summary order")
    return dict(last_report_before=dict(turn=before[0], failed=before[1], passed=before[2]),
                source_edit_turn=edit_turn, first_report_after=dict(turn=after[0], failed=after[1], passed=after[2]))


def recovery_controls(cohort, reader, parser, model_bytes):
    controls = {}
    for task, (name, empty_turn) in TASKS.items():
        row, = (r for r in cohort["rows"] if r["task"] == name)
        folder = EVIDENCE / row["source"]
        stage = folder / folder.name
        records = reader(folder, name, row["receipt_sha256"], row["native"]["replies"])
        receipt, = (stage / "q2/benchmark/jobs").glob("*-" + name + "/*__*/result.json")
        require(sha(receipt) == row["receipt_sha256"] and
                read(receipt)["verifier_result"]["rewards"] == {"reward": 1.0}, "original trial")
        trajectory = receipt.parent / "agent/trajectory.json"
        require(sha(trajectory) == row["native"]["trajectory_sha256"], "original trajectory")
        steps = [step for step in read(trajectory)["steps"] if step["source"] == "agent"]
        following = []
        for index, calls in native_actions(steps, empty_turn - 1):
            path, _, checked = records[index - 1]
            output = checked(path.with_name(path.name.replace(".witness.json", ".output.json")))
            answer, thought, _ = decode(output, model_bytes)
            verified = physical_turn_evidence(steps[index - 1], answer, thought, parser)
            if index == empty_turn:
                require(verified["native_parser_rejection"] and not answer.strip(), "historical empty turn")
            elif not verified["native_parser_rejection"]:
                following.append((index, calls))
        require(bool(following), "missing accepted recovery")
        next_turn, next_calls = following[0]
        control = dict(
            task=name, empty_turn=empty_turn, next_accepted_turn=next_turn,
            next_bash_calls=sum(n == "bash_command" for n, _ in next_calls),
            next_marks_complete=any(n == "mark_task_complete" for n, _ in next_calls),
            subsequent_bash_calls=sum(n == "bash_command" for _, calls in following for n, _ in calls),
            subsequent_completion_markers=sum(n == "mark_task_complete" for _, calls in following for n, _ in calls),
            trajectory_sha256=sha(trajectory), receipt_sha256=sha(receipt))
        if task == "cython":
            control["agent_pytest_observations"] = cython_test_evidence(steps, empty_turn)
        controls[task] = next_calls, control
    return controls


def projection(answer, natural_stop, parser):
    if not natural_stop:
        return "limit", None
    if not answer.strip():
        return "empty", None
    parsed = parser.parse_response(answer.decode("utf-8"))
    if parsed.error:
        return "parser_error", None
    calls = [("bash_command", {"keystrokes": c.keystrokes, "duration": min(c.duration, 60)})
             for c in parsed.commands]
    if parsed.is_task_complete:
        calls.append(("mark_task_complete", {}))
    return "accepted", calls


def input_events(actions):
    return [(kind, args.get("keystrokes")) for kind, args in actions]


def compare(folder, pin, controls, parser, history, references, model_bytes):
    stage, receipt = audited_stage(folder, pin)
    plan = read(stage / "plan.json")
    review = read(stage / "independent-review.json")
    require(read(folder / "local-review.json") == review, "local review replay")
    rows = []
    for run, entry, result in zip(plan["runs"], plan["cases"], review["cases"], strict=True):
        task, arm = ("sqlite", "free") if pin == PREVIOUS_PIN else (entry["task"], entry["arm"])
        seed = result["seed"]
        src = stage / entry["file"]
        inputs = read(src)
        require(sha(src) == entry["sha256"] and inputs["seed"] == seed, "input identity")
        capture = stage / "capture" / run
        meta = read(capture / "capture.json")
        require(meta["case_sha256"] == entry["sha256"] and meta["continuation_complete"] and
                meta["continuation_natural_stop"] == result["natural_stop"], "continuation identity")
        if history:
            expected = history["empty_turns"][task]["arms"][arm]["case_sha256"]
            require(sha(src) == expected and "restore_prompt_tokens" not in inputs and
                    "restored_prompt_tokens" not in meta and "restored_prompt_state_bytes" not in meta, "cold case")
        outputs = capture / "continuation-output.i32"
        ids = [t for t, in struct.iter_unpack("<i", outputs.read_bytes())]
        require(sha(outputs) == result["output_sha256"] and len(ids) == result["generated"], "physical output")
        answer, _, _ = decode(inputs["prefix_ids"] + ids, model_bytes)
        status, calls = projection(answer, result["natural_stop"], parser)
        if references is not None:
            ref = references[task, arm, seed]
            require(ref["output_sha256"] == sha(outputs) and
                    ref["parser_accepted"] == (status == "accepted") and
                    (calls is None or ref["parsed_commands"] == sum(n == "bash_command" for n, _ in calls)),
                    "previously reviewed outcome")
        benchmark, _ = controls[task]
        rows.append(dict(task=task, arm=arm, seed=seed, outcome=status,
                         same_action_kinds=None if calls is None else [n for n, _ in calls] == [n for n, _ in benchmark],
                         same_actions_ignoring_duration=None if calls is None else input_events(calls) == input_events(benchmark),
                         same_native_actions=None if calls is None else calls == benchmark,
                         completion_only=None if calls is None else calls == [("mark_task_complete", {})]))
    return rows, receipt


def audit(history_run=None, history_pin=None):
    tools = {CATALOG: "tokenizer_catalog_sha256", DECODER: "decoder_sha256", LOOP: "loop_checker_sha256"}
    qualified = read(REPORTS / "mini-original-empty-close-2026-11-21.json")
    require(all(sha(file) == qualified[key] for file, key in tools.items()), "native decoder and catalog")
    reader, _, parser = archived_tools()
    cohort = REPORTS / "mini-selected-medium-core19-2026-11-19.json"
    input_report = REPORTS / "mini-native-reasoning-history-2026-11-21.json"
    geometry = read(input_report)
    reference_plan = read(CURRENT / "window-plan.json")
    require(sha(CURRENT / "window-plan.json") == CURRENT_PIN, "reference model identity")
    model_bytes = reference_plan["model_assets"]["qwen"]["stat"]["bytes"]
    controls = recovery_controls(read(cohort), reader, parser, model_bytes)
    if history_run:
        require(history_pin and sha(history_run / "window-plan.json") == history_pin, "frozen history plan")
        require(read(history_run / "window-plan.json")["native_input_report_sha256"] == sha(input_report),
                "history manifest matches the frozen plan")
        work = [(history_run, history_pin)]
        references = None
    else:
        work = [(PREVIOUS, PREVIOUS_PIN), (CURRENT, CURRENT_PIN)]
        references = {(r["task"], r["arm"], r["seed"]): r for r in qualified["cases"]}
    rows, receipts = [], {}
    for folder, pin in work:
        plan = read(folder / "window-plan.json")
        require(all(plan[k] == reference_plan[k] for k in
                    ("lie_client_sha256", "original_penalty_argv", "generation_controls")), "model and sampler")
        for key in ("path", "stat"):
            observed = plan["model_assets"]["qwen"][key]
            expected = reference_plan["model_assets"]["qwen"][key]
            if key == "stat":
                require(all(observed[n] == expected[n] for n in ("bytes", "inode", "mtime_ns", "ctime_ns")), "model metadata")
            else:
                require(observed == expected, "model path")
        group, receipts[pin] = compare(folder, pin, controls, parser, geometry if history_run else None, references, model_bytes)
        rows.extend(group)
    keys = {(r["task"], r["arm"], r["seed"]) for r in rows}
    expected = {(t, a, 42) for t in TASKS for a in ("preserve", "discard")} if history_run else set(references)
    require(keys == expected and len(rows) == len(expected), "complete paired coverage")
    return dict(historical_controls={t: v for t, (_, v) in controls.items()}, cases=rows, receipts=receipts,
                comparisons_include_order_keystrokes_and_capped_duration=True, generated_commands_executed=False,
                new_scored_tasks=0, replay_task_reward=None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--history-run", type=Path)
    cli.add_argument("--plan-sha256")
    args = cli.parse_args()
    if bool(args.history_run) != bool(args.plan_sha256):
        cli.error("--history-run and --plan-sha256 must be supplied together")
    print(json.dumps(audit(args.history_run, args.plan_sha256), indent=2))
