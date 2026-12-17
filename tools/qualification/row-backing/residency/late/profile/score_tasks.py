#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Re-render the two five-block requests and grade visible assistant text."""
import json
from pathlib import Path
import sys

from jinja2.sandbox import ImmutableSandboxedEnvironment

from compare_frontiers import PLANS, check_release
from frontiers import digest, read, require
import tasks

HELPERS = Path(__file__).resolve().parents[4] / "qwen-mtp-confidence"
sys.path.insert(0, str(HELPERS))
from c1_task_score import grade
from gdn_template import encode, load_metadata


RUN = "g01-q4-logit-tasks-20261217-r2"
PLAN = "153bf5fc4dda3af5ba93090718d56da536a6acd513fc0a4acb2b82c6a8efe797"
FAILED = "6514ae5f95346ea9879475068c401d21c48a1dcc928bdc3664dcb50dd8b3710a"


def grade_ids(task, result, vocab, end):
    """Keep the entire fixed-length stream. Score only the first delimited answer."""
    tokens = result["ids"]
    require(all(0 <= token < len(vocab) for token in tokens), "token outside vocabulary")
    boundary = tokens.index(end) if end in tokens else len(tokens)
    text = "".join(vocab[t] for t in tokens[:boundary]).replace("Ġ", " ").replace("Ċ", "\n")
    require(text.isascii(), "outside ASCII fixture")
    result["text"] = text
    result["first_im_end_index"] = boundary if end in tokens else None
    result["passed"] = end in tokens and grade(task, dict(role="assistant", content=text), "stop")


def score(evidence, validation):
    stage = evidence / RUN
    root = stage / "remote"
    plan = read(root / "plan.json")
    receipt = check_release(stage, PLAN, tasks.ORDER)
    parent = evidence / next(reversed(PLANS)) / "remote"
    failed = evidence / RUN.replace("-r2", "-r1")
    old = failed / "remote"
    first = read(old / "plan.json")
    previous = read(old / "strong-closure.json")
    require(digest(old / "plan.json") == FAILED == previous["plan_sha256"]
            and first["predecessor_release_sha256"] == digest(parent / "release.json")
            and first["qualification"]["prompts"] == plan["qualification"]["prompts"]
            and previous["phases"]["exact_recall-base"]["actual_exit_code"] == 1
            and previous["retirement_passed"] and previous["registry_owned"]
            and previous["model_metadata_unchanged"]
            and read(failed / "post-release.log")["scans"] == [{"kfd": [], "owned": []}] * 2
            and plan["predecessor_release_sha256"] == digest(old / "release.json")
            and plan["predecessor_strong_sha256"] == digest(old / "strong-closure.json")
            and all(digest(old / name) == value for name, value in previous["artifact_hashes"].items()),
            "failed chat control custody")
    require(digest(HELPERS / "c1_task_score.py") == plan["qualification"]["grader_sha256"],
            "grading criteria")
    observed = tasks.review(root, PLAN)
    require(observed == read(root / "review.stdout"), "review drift")
    # Use the retained metadata prefix only after confirming the three
    # checksums against the earlier dual-model template qualification.
    header = evidence / "g01-q2-sparse-dpp-auto-quality-20261216-r1" / "q2-prefix.bin"
    asset = read(evidence / "g01-q2-hc-auto-20261217-r1" / "plan.json")["model_assets"]["qwen_q2"]
    reference = read(validation / "g01-halo-qwen-c8-template-2026-12-13.json")
    template, vocab, merges, identity = load_metadata(header, asset)
    require(identity == reference["tokenizer_sha256"] == plan["qualification"]["tokenizer_sha256"],
            "vocab, template or merges changed")
    render = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(template).render
    ids = {token: i for i, token in enumerate(vocab)}
    ranks = {tuple(pair.split(" ")): i for i, pair in enumerate(merges)}
    for arm, result in observed.items():
        task = arm.split("-")[0]
        rendered = render(messages=tasks.fixture(task)["messages"], add_generation_prompt=True,
                          enable_thinking=False)
        expected = encode(rendered, ids, ranks)
        prompt, = (r["physical_ids"] for r in map(json.loads, (root / (arm + ".jsonl")).read_bytes().splitlines())
                   if r["event"] == "input")
        require(expected == prompt, "physical input mismatch " + arm)
        grade_ids(task, result, vocab, ids["<|im_end|>"])
    equal = {task: observed[task + "-base"]["ids"] == observed[task + "-trial"]["ids"]
             for task in tasks.TASKS}
    return dict(schema="g01.q4.10k.tasks.v1", promoted=False, timing=False, receipt=receipt,
                failed_chat_plan=FAILED, failed_chat_release=plan["predecessor_release_sha256"],
                tokenizer_sha256=identity, prompt_tokens=10240, exact_output_ids=equal, runs=observed)


if __name__ == "__main__":
    print(json.dumps(score(*map(Path, sys.argv[1:])), indent=2, sort_keys=True))
