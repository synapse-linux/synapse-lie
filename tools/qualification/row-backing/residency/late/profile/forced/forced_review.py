#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Independent review of a paired Q4 C1 continuation. Scores never supply timings."""
import json
import math
from pathlib import Path
import re
import sys

from frontiers import SOURCE, INPUT, digest, phase, read, require

ORDER = ("fixed-base-a", "fixed-trial-a", "fixed-trial-b", "fixed-base-b",
         "score-trial", "score-base")
PARENT = "g01-q4-profile-routing-20261217-r1"


def commands(source, dest):
    steps = [dict(source["work"][0])]
    for name in ORDER:
        mode, arm, *_ = name.split("-")
        step = phase(source, dest, arm + "-a")
        args = step["argv"]
        require(args.pop() == "--ar-frontier-details", "unexpected observation")
        args[args.index("--output") + 1] = str(dest / (name + ".jsonl"))
        args[args.index("--gen-tokens") + 1] = "128"
        step["env"]["G01_Q4_REPLAY"] = mode
        step["name"] = name
        steps.append(step)
    for step in steps:
        step["argv"] = [str(dest / "bench"), *step["argv"][1:]]
    return steps


def scores(rows, targets, first):
    require(len(rows) == len(targets) == 128, "score count")
    losses = []
    hits = 0
    for i, record in enumerate(rows):
        position, expected, best, chosen, maximum, total, loss, sha = record
        require(position == 10240 + i and targets[i] == expected and 0 <= best < 248320
                and math.isfinite(chosen) and math.isfinite(maximum) and chosen <= maximum
                and 1 <= total <= 248320 and math.isfinite(loss) and loss >= 0
                and math.isclose(loss, maximum-chosen+math.log(total), abs_tol=1e-12, rel_tol=1e-12)
                and re.fullmatch("[a-f0-9]{64}", sha), "token score")
        if not i:
            require(sha == first and expected == 378 and best == 11, "first prefill logits")
        hits += best == expected
        losses.append(loss)
    return dict(first_logits=first, first_nll=losses[0], mean_nll=math.fsum(losses)/len(losses),
                argmax_hits=hits, scored=len(losses))


def inspect_forced(rows, lines, tokens, build, name, first):
    mode, arm, *_ = name.split("-")
    trial = int(arm == "trial")

    def only(event):
        row, = (r for r in rows if r["event"] == event)
        return row

    def trace(label):
        return [json.loads(line.split(" ", 1)[1]) for line in lines if line.startswith(label + " ")]

    ident, inp, job, point, end = map(only, ("identity", "input", "job", "walk_point", "complete"))
    expected = dict(build_id=build, suite="corpus-walk-core", measurement_contract="core-corpus-walk-v2",
                    ctx_start=10240, ctx_max=10240, step_incr=2048, frontier_count=1,
                    context_capacity=262273, rope_scaling="yarn2", users=1, mode="ar",
                    prefill_chunk=2048, input_kind="physical-tokens", output_limit=128, warmups=0,
                    repetitions=1, eos_policy="ignore", cache_policy="off", prefix_cache_bytes=0,
                    live_session_cache=False)
    require(expected.items() <= ident.items() and rows[-1] == end and end["exit_code"] == 0,
            name + " identity")
    require(inp["physical_ids"] == tokens[:10240] and inp["physical_ids_sha256"] == INPUT, name + " input")
    for record in (job, point):
        require(record["prefill_tokens"] == record["prompt_tokens"] == 10240
                and record["cached_tokens"] == 0 and record["output_tokens"] == 128,
                name + " physical counts")
    target = tokens[10240:10368]
    require(job["output_ids"] == target and job["decode_calls"] == 128 and job["finish"] == "length"
            and job["mtp_drafted_tokens"] == job["mtp_accepted_tokens"] == 0
            and point["restore_method"] == "none" and point["replayed_tokens"] == 0
            and point["decode_ns"] == job["checkpoint_decode_ns"] > 0
            and point["prefill_ns"] == job["checkpoint_prefill_ns"] > 0, name + " continuation")
    acquired, = trace("G01_ACQUIRE")
    profiles = trace("G01_PROFILE")
    expected = [[2048*i, 0, 0, 1, 31, 36, 47, 48, 0] for i in range(4)]
    expected.append([8192, 0, 0, trial, trial*31, trial*36, trial*47, trial*48, 0])
    require(acquired[:3] == [10240, 128, 16384] and acquired[-1] == 0 and profiles == expected,
            name + " prefill path")
    require([line for line in lines if line.startswith("G01_FORCED ")] ==
            [f"G01_FORCED {mode} 10240 128"], name + " wrapper")
    observed = trace("G01_LOSS")
    if mode == "score":
        return scores(observed, target, first)
    require(not observed, "scoring during timing")
    return dict(pp_ns=point["prefill_ns"], tg_ns=point["decode_ns"], calls=job["decode_calls"],
                dispatch=profiles[-1])


def review(root, parent, expected):
    require(digest(root/"plan.json") == expected and digest(parent/"plan.json") == SOURCE, "plans")
    plan, source = (read(p/"plan.json") for p in (root, parent))
    dest = Path(plan["predecessor_release"]).parent.parent / plan["label"]
    require(plan["work"] == commands(source, dest) and
            digest(root/"bench") == plan["assets"]["bench"]["sha256"] and
            digest(parent/"tokens.json") == source["tokens_sha256"], "frozen inputs")
    tokens = read(parent/"tokens.json")
    result = {}
    for step in plan["work"]:
        name = step["name"]
        cmd, code = (read(root/f"{name}-{suffix}.json") for suffix in ("command", "exit"))
        require(cmd["argv"] == step["argv"] and step["env"].items() <= cmd["env"].items() and
                code["actual_exit_code"] == 0 and not code["error"] and code["peak_cpu_mc"] <= 100000,
                name + " exit")
        if name in ORDER:
            result[name] = inspect_forced(
                list(map(json.loads, (root/(name+".jsonl")).read_bytes().splitlines())),
                (root/(name+".stderr")).read_text().splitlines(), tokens,
                source["assets"]["bench"]["identity"]["build_id"], name,
                plan["qualification"]["logits"][name.split("-")[1] + "-a"][0])
    return result


if __name__ == "__main__":
    root = Path(sys.argv[1])
    print(json.dumps(review(root, root.parent/PARENT, sys.argv[2]), sort_keys=True))
