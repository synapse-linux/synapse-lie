#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Review fresh Q4 10K AR decisions separately from incremental walk timing."""
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys


SOURCE = "87b5a7587be435d2c4c8fb1eff2a8ac92efa102beb4cb7823afbf12fd71986a7"
INPUT = "393203373d5a8bf9408be4f6982a93d8204fe3c8f48c5fd5e77240db52101f58"
# Extended automatic profile, SSM panel override, late panel eligibility.
CASES = {
    "base-a": (0, None, None), "trial-a": (1, None, None),
    "panel-only": (0, 1, None), "without-panel": (1, None, 0),
    "trial-b": (1, None, None), "base-b": (0, None, None),
    "without-hc": (1, None, None), "without-both": (1, None, 0),
    "without-order": (1, None, None), "without-three": (1, None, 0),
}
NO_HC = ("without-hc", "without-both", "without-three")
ORDERS = {
    "g01-q4-logit-prefix-20261217-r1":
        ("base-a", "trial-a", "panel-only", "without-panel", "trial-b", "base-b"),
    "g01-q4-logit-hc-20261217-r1":
        ("trial-a", "without-hc", "without-both", "base-a"),
    "g01-q4-logit-gate-20261217-r1":
        ("trial-a", "without-order", "without-three", "without-both"),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def phase(source, directory, name):
    """Preserve the same executable, prompt, context allocation and chunk."""
    extended, panel, late = CASES[name]
    job = source["work"][1]
    args = job["argv"].copy()
    for flag, value in (("--ctx-start", "10240"), ("--ctx-max", "10240"),
                        ("--gen-tokens", "3"), ("--output", str(directory / (name + ".jsonl")))):
        args[args.index(flag) + 1] = value
    env = dict(job["env"], G01_Q4_PROFILE_20K=str(extended))
    if panel is not None:
        env["LIE_DIAG_QWEN_GDN_SSM_PANEL16"] = str(panel)
    if late is not None:
        env["LIE_DIAG_QWEN_LATE_GDN_PANEL16"] = str(late)
    if name in NO_HC:
        env["LIE_DIAG_QWEN_Q4_LATE_RESIDUAL"] = "0"
    if name in ("without-order", "without-three"):
        env["LIE_DIAG_QWEN_Q4_MIXED_LATE"] = "0"
    return dict(name=name, argv=args + ["--ar-frontier-details"], env=env, timeout_s=150)


def inspect(rows, lines, tokens, build, name):
    def one(kind):
        row, = (r for r in rows if r["event"] == kind)
        return row

    ident = one("identity")
    expected = dict(build_id=build, suite="corpus-walk-core", measurement_contract="core-ar-frontier-v1",
                    ctx_start=10240, ctx_max=10240, step_incr=2048, frontier_count=1,
                    context_capacity=262273, rope_scaling="yarn2", users=1, mode="ar",
                    prefill_chunk=2048, input_kind="physical-tokens", output_limit=3, warmups=0,
                    repetitions=1, eos_policy="ignore", cache_policy="off", prefix_cache_bytes=0,
                    live_session_cache=False)
    require(expected.items() <= ident.items(), name + " identity")
    require(rows[-1] == one("complete") and rows[-1]["exit_code"] == 0, name + " incomplete")
    inp, job, point = map(one, ("input", "job", "walk_point"))
    require(inp["physical_ids"] == tokens[:10240] and inp["physical_ids_sha256"] == INPUT, name + " prefix")
    for record in (job, point):
        require(record["prefill_tokens"] == record["prompt_tokens"] == 10240 and
                record["cached_tokens"] == 0 and record["output_tokens"] == 3, name + " lengths")
    require(point["restore_method"] == "none" and point["replayed_tokens"] == 0 and
            job["finish"] == "length" and job["mtp_drafted_tokens"] == job["mtp_accepted_tokens"] == 0,
            name + " cold AR")
    profile = [json.loads(s.split(" ", 1)[1]) for s in lines if s.startswith("G01_PROFILE ")]
    extended, panel, late = CASES[name]
    expected_profile = [[i * 2048, 0, 0, 1, 31, 36, 47, 48, 0] for i in range(4)]
    expected_profile.append([8192, 0, 0, extended, 31 * extended,
                             36 if panel or (extended and late != 0) else 0,
                             0 if name in NO_HC else 47 * extended, 48 * extended, 0])
    require(profile == expected_profile, name + " dispatch " + repr(profile))
    summary = one("ar_frontier_summary")
    require(summary["complete"] and summary["selected_matches_output"] and
            summary["captured_tokens"] == summary["expected_tokens"] == 3 and
            summary["missed_events"] == summary["incomplete_scopes"] == 0, name + " capture")
    scores = [r for r in rows if r["event"] == "ar_frontier"]
    ids = job["output_ids"]
    require(len(scores) == len(ids) == 3, name + " count")
    for i, row in enumerate(scores):
        best, second = row["argmax_id"], row["runner_up_id"]
        a, b = row["argmax_logit"], row["runner_up_logit"]
        require(row["position"] == 10240 + i and best == row["selected_id"] == ids[i]
                and 0 <= best < row["vocabulary"] and 0 <= second < row["vocabulary"]
                and best != second and math.isfinite(a) and math.isfinite(b)
                and row["selected_logit"] == a >= b
                and re.fullmatch("[0-9a-f]{64}", row["full_logits_sha256"]), name + " decision")
    return dict(profile=profile, ids=ids, scores=scores)


def review(root, source_root, expected):
    require(digest(root / "plan.json") == expected and digest(source_root / "plan.json") == SOURCE,
            "plans")
    plan, source = (read(d / "plan.json") for d in (root, source_root))
    require(digest(source_root / "bench") == source["assets"]["bench"]["sha256"]
            and digest(source_root / "tokens.json") == source["tokens_sha256"], "source inputs")
    tokens = read(source_root / "tokens.json")
    output = Path(plan["predecessor_release"]).parent.parent / plan["label"]
    order = ORDERS[plan["label"]]
    require(plan["work"] == [source["work"][0]] + [phase(source, output, k) for k in order], "arms")
    runs = {}
    for step in plan["work"]:
        name = step["name"]
        cmd, result = (read(root / (name + "-" + suffix + ".json")) for suffix in ("command", "exit"))
        require(cmd["argv"] == step["argv"] and step["env"].items() <= cmd["env"].items()
                and result["actual_exit_code"] == 0 and result["error"] is None
                and result["peak_cpu_mc"] <= 100000, name + " execution")
        if name in CASES:
            rows = [json.loads(s) for s in (root / (name + ".jsonl")).read_text().splitlines()]
            lines = (root / (name + ".stderr")).read_text().splitlines()
            runs[name] = inspect(rows, lines, tokens, source["assets"]["bench"]["identity"]["build_id"], name)
    repeat = {arm: runs[arm + "-a"] == runs[arm + "-b"] for arm in ("base", "trial")
              if arm + "-b" in runs}
    return dict(plan_sha256=expected, repeat=repeat, runs=runs)


if __name__ == "__main__":
    root = Path(sys.argv[1])
    source_root = (Path(sys.argv[3]) if len(sys.argv) == 4 else
                   root.parent / "g01-q4-profile-routing-20261217-r1")
    print(json.dumps(review(root, source_root, sys.argv[2]), sort_keys=True))
