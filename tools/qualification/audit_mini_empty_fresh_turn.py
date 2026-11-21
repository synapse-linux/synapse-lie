# SPDX-License-Identifier: MIT
"""Compare fresh model replies to the accepted action after each historical empty turn."""
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from audit_mini_close_replays import (
    CURRENT, CURRENT_PIN, EVIDENCE, REPORTS, archived_tools, audited_stage, decode,
    original_control, read, require, sha,
)
from audit_mini_history_actions import input_events, projection, recovery_controls

PLAN = "8879a53a753e81fb243ba0581c536de78ce84ffafc424a88ae70b3e005d8347a"


def audit():
    stage, receipts = audited_stage(EVIDENCE / "mini-empty-fresh-turn-20261121-r1324", PLAN)
    review = read(stage / "independent-review.json")
    with tempfile.TemporaryDirectory() as tmp:
        replay = Path(tmp) / "review.json"
        subprocess.run([sys.executable, "-B", stage / "review_capture.py", stage, PLAN, replay],
                       check=True, capture_output=True)
        require(read(replay) == review, "local reviewer replay")
    plan = read(stage / "plan.json")
    require(sha(CURRENT / "window-plan.json") == CURRENT_PIN, "paired control plan")
    previous = read(CURRENT / "window-plan.json")
    require(all(plan[k] == previous[k] for k in
                ("original_penalty_argv", "generation_controls", "lie_client_sha256")), "model sampler")
    model = plan["model_assets"]["qwen"]["stat"]["bytes"]
    cohort = read(REPORTS / "mini-selected-medium-core19-2026-11-19.json")
    reader, _, parser = archived_tools()
    recovery = recovery_controls(cohort, reader, parser, model)
    original = {t: original_control(cohort, t, plan, model, parser)[0] for t in ("nginx", "sqlite")}
    sessions = read(stage / "capture-session.json")["servers"]
    scores, rows = {}, []
    for case, rec, proc in zip(plan["cases"], review["cases"], sessions, strict=True):
        task, seed = case["task"], case["seed"]
        prompt, original_output, _ = original[task]
        source = stage / case["file"]
        inputs = read(source)
        require(sha(source) == case["sha256"] and case["arm"] == "fresh" and
                inputs["seed"] == rec["seed"] == seed and inputs["prompt_ids"] == prompt and
                inputs["prefix_ids"] == [] and "restore_prompt_tokens" not in inputs, "fresh physical input")
        require(proc["name"] == rec["name"] and proc["actual_exit_code"] == 0 and
                proc["mapped_runtime_observed"], "native model process")
        capture = stage / "capture" / rec["name"]
        meta = read(capture / "capture.json")
        require(meta["case_sha256"] == case["sha256"] and meta["forced_prefix_count"] == 0 and
                meta["generation_controls"] == plan["generation_controls"] and meta["continuation_complete"],
                "capture and sampling policy")
        frontier = sha(capture / "forced-frontier.f32")
        require(scores.setdefault(task, frontier) == frontier == rec["vocabulary_sha256"], "first scores")
        output = capture / "continuation-output.i32"
        ids = [i for i, in struct.iter_unpack("<i", output.read_bytes())]
        require(sha(output) == rec["output_sha256"] and len(ids) == rec["generated"] and
                ids[0] == rec["first_token"], "reviewed physical output")
        answer, thought, delivery = decode(ids, model, check_loop=True)
        outcome, calls = projection(answer, rec["natural_stop"], parser)
        benchmark, control = recovery[task]
        shared = next((i for i, (a, b) in enumerate(zip(ids, original_output)) if a != b),
                      min(len(ids), len(original_output)))
        rows.append(dict(task=task, turn=case["turn"], seed=seed, prompt_tokens=len(prompt),
                         historical_reasoning_tokens=len(original_output), historical_prefix_match_tokens=shared,
                         generated_tokens=len(ids), reasoning_bytes=len(thought), answer_bytes=len(answer),
                         reasoning_open=delivery["reasoning_open"], token_loops=delivery["token_loop_episodes"],
                         terminal_id=rec["terminal_id"], natural_stop=rec["natural_stop"], outcome=outcome,
                         commands=None if calls is None else sum(n == "bash_command" for n, _ in calls),
                         marked_complete=None if calls is None else any(n == "mark_task_complete" for n, _ in calls),
                         next_original_accepted_turn=control["next_accepted_turn"],
                         matches_next_original_action=None if calls is None else calls == benchmark,
                         matches_ignoring_duration=None if calls is None else input_events(calls) == input_events(benchmark),
                         first_scores_sha256=frontier, input_sha256=case["sha256"], output_sha256=sha(output),
                         model_process_wall_seconds=round(proc["wall_seconds"], 3)))
    require(sorted((r["task"], r["seed"]) for r in rows) ==
            [(t, s) for t in sorted(original) for s in (42, 43)], "paired case coverage")
    return dict(plan_sha256=PLAN, historical_rng_recovered=False, forced_response_tokens=0,
                scored_tasks=0, generated_commands_executed=0, cases=rows, receipts=receipts)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
