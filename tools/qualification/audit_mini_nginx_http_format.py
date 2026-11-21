# SPDX-License-Identifier: MIT
"""Compare HTTP JSON-mode and text replies to the same original nginx turn."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from audit_mini_close_replays import (
    EVIDENCE, REPORTS, archived_tools, audited_stage, decode, original_control, read, require,
)
from audit_mini_history_actions import projection, recovery_controls

PLAN = "71554e895a6ff4c7af5216fc5bceb86fa0000a2307974f74eb201307ebb19052"


def audit():
    stage, receipts = audited_stage(EVIDENCE / "mini-nginx-json-response-20261121-r1325", PLAN)
    plan = read(stage / "plan.json")
    review = read(stage / "independent-review.json")
    with tempfile.TemporaryDirectory() as tmp:
        replay = Path(tmp) / "review.json"
        subprocess.run([sys.executable, "-B", stage / "review_capture.py", stage, PLAN, replay], check=True)
        require(read(replay) == review, "local frozen reviewer replay")
    model_bytes = plan["model_assets"]["qwen"]["stat"]["bytes"]
    reader, _, parser = archived_tools()
    cohort = read(REPORTS / "mini-selected-medium-core19-2026-11-19.json")
    original, _ = original_control(cohort, "nginx", plan, model_bytes, parser)
    expected, control = recovery_controls(cohort, reader, parser, model_bytes)["nginx"]
    require(original[0] == read(stage / "original-prompt.json"), "original physical prompt")
    rows, outputs, requests = [], {}, {}
    for spec, rec in zip(plan["cases"], review["cases"], strict=True):
        name = rec["name"]
        require(spec["name"] == name, "review order")
        requests[name] = read(stage / spec["request_file"])
        capture = stage / "http/capture"
        path, = capture.glob(f"*-{rec['job']}.0.output.json")
        ids = outputs[name] = read(path)
        answer, thought, decoded = decode(ids, model_bytes, check_loop=True)
        choice, = read(stage / "http" / (name + "-response.json"))["choices"]
        message = choice["message"]
        require(answer == (message.get("content") or "").encode() and
                thought == (message.get("reasoning_content") or "").encode(), "physical/HTTP delivery")
        outcome, calls = projection(answer, choice["finish_reason"] == "stop", parser)
        rows.append(dict(**rec, outcome=outcome, reasoning_open=decoded["reasoning_open"],
                         loop_episodes=decoded["token_loop_episodes"],
                         action_types=None if calls is None else [kind for kind, _ in calls],
                         matches_next_original_action=None if calls is None else calls == expected))
    pairs = []
    for seed in (42, 43):
        text, obj = f"text-{seed}", f"json-{seed}"
        require(requests[text]["seed"] == seed and "response_format" not in requests[text] and
                requests[obj] == dict(requests[text], response_format={"type": "json_object"}),
                "format-only request difference")
        a, b = outputs[text], outputs[obj]
        common = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        pairs.append(dict(seed=seed, common_output_prefix_tokens=common, identical_physical_output=a == b))
    require(requests["text-43"] == dict(requests["text-42"], seed=43), "seed-only control")
    return dict(plan_sha256=PLAN, task="nginx-request-logging", turn=3, next_original_turn=control["next_accepted_turn"],
                cases=rows, pairs=pairs, scored_tasks=0, generated_commands_executed=0, receipts=receipts)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
