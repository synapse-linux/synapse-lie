# SPDX-License-Identifier: MIT
"""Compare HTTP responses on the same original nginx turn using Harbor's parser."""
import argparse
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
GUARD_PLAN = "a06db8455ad7e2fcc0ba8faa1fd776b6341e39b75f414750c7500d6ddd3d3261"


def audit(stop_policy=False):
    if stop_policy:
        folder, pin = "mini-nginx-answer-pair-20261121-r1327", GUARD_PLAN
    else:
        folder, pin = "mini-nginx-json-response-20261121-r1325", PLAN
    stage, receipts = audited_stage(EVIDENCE / folder, pin)
    plan = read(stage / "plan.json")
    review = read(stage / "independent-review.json")
    with tempfile.TemporaryDirectory() as tmp:
        replay = Path(tmp) / "review.json"
        subprocess.run([sys.executable, "-B", stage / "review_capture.py", stage, pin, replay], check=True)
        require(read(replay) == review, "local frozen reviewer replay")
    model_bytes = plan["model_assets"]["qwen"]["stat"]["bytes"]
    reader, _, parser = archived_tools()
    cohort = read(REPORTS / "mini-selected-medium-core19-2026-11-19.json")
    original, _ = original_control(cohort, "nginx", plan, model_bytes, parser)
    expected, control = recovery_controls(cohort, reader, parser, model_bytes)["nginx"]
    require(original[0] == read(stage / "original-prompt.json"), "original physical prompt")
    rows, outputs, requests = [], {}, {}
    for spec, rec in zip(plan["cases"], review["cases"], strict=True):
        name = rec["case" if stop_policy else "name"]
        require(spec["name"] == name, "review order")
        requests[name] = read(stage / spec["request_file"])
        arm = stage / (name.split("-")[0] if stop_policy else "http")
        capture = arm / "capture"
        path, = capture.glob(f"*-{rec['job']}.0.output.json")
        ids = outputs[name] = read(path)
        answer, thought, decoded = decode(ids, model_bytes, check_loop=True)
        choice, = read(arm / (name + "-response.json"))["choices"]
        message = choice["message"]
        require(answer == (message.get("content") or "").encode() and
                thought == (message.get("reasoning_content") or "").encode(), "physical/HTTP delivery")
        outcome, calls = projection(answer, choice["finish_reason"] == "stop", parser)
        if stop_policy:
            require(rec["reasoning_open"] == decoded["reasoning_open"] and
                    rec["loop_episodes"] == decoded["token_loop_episodes"], "phase and loop accounting")
        rows.append(dict(rec, outcome=outcome, reasoning_open=decoded["reasoning_open"],
                         loop_episodes=decoded["token_loop_episodes"],
                         action_types=None if calls is None else [kind for kind, _ in calls],
                         matches_next_original_action=None if calls is None else calls == expected))
    pairs = []
    for seed in (42, 43):
        left, right = (f"off-{seed}", f"on-{seed}") if stop_policy else (f"text-{seed}", f"json-{seed}")
        require(requests[left]["seed"] == seed and "response_format" not in requests[left], "baseline request")
        expected_request = requests[left] if stop_policy else dict(requests[left], response_format={"type": "json_object"})
        require(requests[right] == expected_request, "matched requests")
        a, b = outputs[left], outputs[right]
        common = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        pairs.append(dict(seed=seed, common_output_prefix_tokens=common, identical_physical_output=a == b))
    baseline = "off" if stop_policy else "text"
    require(requests[baseline + "-43"] == dict(requests[baseline + "-42"], seed=43), "seed-only control")
    if stop_policy:
        old_stage, _ = audited_stage(EVIDENCE / "mini-nginx-json-response-20261121-r1325", PLAN)
        previous = {r["name"]: r for r in read(old_stage / "independent-review.json")["cases"]}
        for pair in pairs:
            seed = pair["seed"]
            old_case = previous[f"text-{seed}"]
            path, = (old_stage / "http/capture").glob(f"*-{old_case['job']}.0.output.json")
            require(requests[f"off-{seed}"] == read(old_stage / f"text-{seed}.json"), "historical HTTP input")
            pair["baseline_reproduced_prior_output"] = outputs[f"off-{seed}"] == read(path)
    return dict(plan_sha256=pin, task="nginx-request-logging", turn=3, next_original_turn=control["next_accepted_turn"],
                cases=rows, pairs=pairs, scored_tasks=0, generated_commands_executed=0, receipts=receipts)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--stop-policy", action="store_true", help="Evaluate the plain-chat answer policy")
    print(json.dumps(audit(cli.parse_args().stop_policy), indent=2))
