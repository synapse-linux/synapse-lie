# SPDX-License-Identifier: MIT
"""Locate reasoning-budget interventions in the eight original paired Mini trials."""
import json
import re

from audit_mini_early_reasoning_budget import (
    EVIDENCE, REPORTS, SUFFIX, archived_tools, read, require, sha,
)


def option_values(args, name):
    return [args[i + 1] for i, arg in enumerate(args) if arg == name]


def common_prefix(left, right):
    return next((i for i, (a, b) in enumerate(zip(left, right)) if a != b),
                min(len(left), len(right)))


def measure_arm(task, arm, budget, turns, observe, parser):
    directory = EVIDENCE / arm["scope"]
    stage = directory / directory.name
    plan_path = stage / "plan.json"
    proof = read(directory / "collection-verification.json")
    require(sha(plan_path) == proof["plan_sha256"], "archived plan")
    plan = read(plan_path)
    args = plan["server_arguments"]
    breakers = option_values(args, "--dry-sequence-breaker")
    require(breakers == plan["expected_dry_defaults"]["sequence_breakers"], "DRY arguments")
    require(option_values(args, "--reasoning-budget") == ([str(budget)] if budget else []),
            "budget argument")
    records = turns(directory, task, arm["receipt_sha256"], arm["calls"])
    first, _, checked = records[0]
    request = checked(first.with_name(first.name.replace(".0.witness", ".request")))
    require(set(request) == {"model", "messages"} and len(request["messages"]) == 1
            and request["model"] in option_values(args, "--model-id"), "first original request")
    message, = request["messages"]
    require(set(message) == {"role", "content"} and message["role"] == "user", "first message")
    normalized, substitutions = re.subn(r"(?<=root@)[0-9a-f]{12}(?=:/app#)",
                                        "<host>", message["content"])
    require(substitutions == 1, "initial terminal hostname")
    first_prompt = checked(first.with_name(first.name.replace("witness", "prompt")))
    first_output = checked(first.with_name(first.name.replace("witness", "output")))
    job, = [job for job in plan["evaluation"]["jobs"] if job["task"] == task]
    trajectory, = (stage / "q2/benchmark/jobs" / job["job_name"]).glob("*__*/agent/trajectory.json")
    steps = [step for step in checked(trajectory)["steps"] if step["source"] == "agent"]
    forced = []
    excess = 0
    over = 0
    reasoning = 0
    for number, ((path, witness, checked), step) in enumerate(zip(records, steps, strict=True), 1):
        require(witness["reasoning_token_limit"] == budget, "effective budget")
        count = witness["reasoning_tokens"]
        reasoning += count
        # The 8192nd token of the forced three-token suffix is an answer separator.
        excess += max(0, count - 8191)
        over += count > 8191
        if witness["forced_reasoning_tokens"]:
            ids = checked(path.with_name(path.name.replace("witness", "output")))
            require(witness["forced_reasoning_tokens"] == len(SUFFIX) and count == budget - 1
                    and tuple(ids[budget-len(SUFFIX):budget]) == SUFFIX, "physical close suffix")
            event = observe(step, parser)
            forced.append(dict(turn=number, output_tokens=len(ids),
                               tokens_after_suffix=len(ids) - budget,
                               native_rejection=event["native_parser_rejection_recorded"],
                               recorded_tool_calls=len(step.get("tool_calls") or [])))
    require(reasoning == arm["reasoning_tokens"] and [r["turn"] for r in forced] == arm["forced_turns"],
            "published counts")
    row = dict(plan_sha256=proof["plan_sha256"], receipt_sha256=arm["receipt_sha256"],
               sequence_breakers=breakers, replies=len(steps), reasoning_tokens=reasoning,
               replies_above_8191=over, reasoning_tokens_above_8191=excess,
               forced=forced, first_prompt_tokens=len(first_prompt),
               first_output_tokens=len(first_output))
    return row, normalized, first_prompt, first_output


def main():
    if not __debug__:
        raise RuntimeError("Archived readers require enabled assertions")
    source = REPORTS / "mini-budget-four-original-tasks-2026-11-21.json"
    require(sha(source) == "c2380e893eb3ef7ce1a90ba13037b7cf48bf5273b61aa90b0e1aeddbc94777d6",
            "paired reports")
    turns, observe, parser = archived_tools()
    rows = []
    for pair in read(source)["tasks"]:
        task = pair["task"]
        a, a_text, a_input, a_output = measure_arm(task, pair["control"], 0, turns, observe, parser)
        b, b_text, b_input, b_output = measure_arm(task, pair["candidate"], 8192, turns, observe, parser)
        require(a["sequence_breakers"] == b["sequence_breakers"], "within-pair breakers")
        require(a_text == b_text and a_input != b_input, "task text and physical first prompt")
        rows.append(dict(task=task, control=a, budget8192=b,
                         first_prompt_shared_prefix=common_prefix(a_input, b_input),
                         first_output_shared_prefix=common_prefix(a_output, b_output)))
    return dict(paired_report_sha256=sha(source), tasks=rows,
                bracket_breaker_pairs=[r["task"] for r in rows if "[" in r["control"]["sequence_breakers"]],
                total_control_excess=sum(r["control"]["reasoning_tokens_above_8191"] for r in rows),
                total_reasoning_difference=sum(r["control"]["reasoning_tokens"]
                                               - r["budget8192"]["reasoning_tokens"] for r in rows),
                scope="Matched task and model settings within each pair. The original first message differs only by the container hostname. These unseeded trials have different physical inputs and subsequent trajectories.")


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, allow_nan=False))
