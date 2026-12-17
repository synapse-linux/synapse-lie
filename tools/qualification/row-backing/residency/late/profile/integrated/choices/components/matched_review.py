#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check original Q4 C1 jobs, exact forced histories and the unforced target scores."""
import json
import math
from pathlib import Path
import re
import sys

from choice_review import BUILD, INPUT, PARENT, SWITCH, digest, id_hash, read, require

LABEL = "g01-q4-components-14k-20261217-r2"
POINTS = 9
STRIDE = 2048
HASHES = dict(reference="c177ec2e3977c549ce7761be294d2cce74ac9c2b0c4df78fa2fa9c4c611c7572",
              corpus="e664b51636ce5c8b91761dec5e9913c9f2f64462e5ea9de0884f065c8e5d5e59")
PANEL = "LIE_DIAG_QWEN_LATE_GDN_PANEL16"
HC = "LIE_DIAG_QWEN_Q4_LATE_RESIDUAL"
ORDERED = "LIE_DIAG_QWEN_Q4_MIXED_LATE"
ARMS = {
    "base": {}, "full": {SWITCH: "1"}, "wide": {SWITCH: "1", PANEL: "0", HC: "0"},
    "panel": {SWITCH: "1", HC: "0"}, "hc": {SWITCH: "1", PANEL: "0"},
    "unordered": {SWITCH: "1", PANEL: "0", HC: "0", ORDERED: "0"},
}
ORDER = ("base-a", "full-a", "wide", "panel", "hc", "unordered", "full-b", "base-b",
         "base-corpus", "wide-corpus", "full-corpus")


def variant(name):
    require(name in ORDER, "unknown arm")
    return name.split("-")[0], "corpus" if name.endswith("-corpus") else "reference"


def commands(dest, model):
    masked = dict(HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1", CUDA_VISIBLE_DEVICES="-1")
    bench = str(dest/"bench")
    steps = [dict(argv=[bench, "--build-info"], timeout_s=15, env=masked, name="preflight-bench")]
    for name in ORDER:
        arm, mode = variant(name)
        args = [bench, "--suite", "corpus-walk-core", "--model", model, "--tokens-file",
                str(dest.parent/PARENT/"tokens.json"), "--ctx-alloc", "262273", "--ctx-start", "2048",
                "--ctx-max", "18432", "--step-incr", "2048", "--prefill-chunk", "2048",
                "--rope-scaling", "yarn2", "--gen-tokens", "128" if mode == "corpus" else "7",
                "--users", "1", "--warmups", "0", "--repetitions", "1", "--ignore-eos",
                "--kv-live-session-cache", "off", "--kv-cache-ram-mb", "0", "--restore", "auto",
                "--timeout-ms", "180000", "--output", str(dest/(name+".jsonl"))]
        env = dict(LIE_BENCH_FORCE_SNAPSHOT="1", G01_TRAJECTORY=mode, **ARMS[arm])
        steps.append(dict(name=name, env=env, argv=args, timeout_s=210))
    return steps


def validate_score(row, length, slot, token):
    require(len(row) == 11 and row[:3] == [length, slot, token] and
            all(type(k) is int for k in row[:4]) and 0 <= row[3] < 248320
            and re.fullmatch("[0-9a-f]{64}", row[10]), "target or digest")
    require(all(math.isfinite(x) for x in row[4:10]) and 1 <= row[6] <= 248320 and
            max(row[4], *row[7:10]) <= row[5], "logit bounds")
    for identity, value in zip([token, 11, 1789, 248068], [row[4], *row[7:10]]):
        if identity == row[3]:
            require(value == row[5], "winner")
        if identity == token:
            require(value == row[4], "target")


def inspect(rows, lines, tokens, name):
    arm, mode = variant(name)
    steps = 128 if mode == "corpus" else 7
    ident, = [v for v in rows if v["event"] == "identity"]
    expect = dict(build_id=BUILD, execution="shared-reactive-core", mode="ar", mtp_model="",
                  ctx_start=STRIDE, ctx_max=POINTS*STRIDE, step_incr=STRIDE, users=1,
                  context_capacity=262273, rope_scaling="yarn2", prefill_chunk=STRIDE,
                  warmups=0, repetitions=1, eos_policy="ignore", output_limit=steps,
                  input_kind="physical-tokens", measurement_contract="core-corpus-walk-v2",
                  cache_policy="off", prefix_cache_bytes=0, live_session_cache=False)
    require(expect.items() <= ident.items() and ident["generation"]["temperature"] == 0
            and rows[-1]["event"] == "complete" and rows[-1]["exit_code"] == 0, name+" identity")
    prompts, jobs, points = ([v for v in rows if v["event"] == tag]
                             for tag in ("input", "job", "walk_point"))
    trace = [json.loads(v.split(" ", 1)[1]) for v in lines if v.startswith("G01_PREFILL ")]
    scores = [json.loads(v.split(" ", 1)[1]) for v in lines if v.startswith("G01_MATCH ")]
    require(len(prompts) == len(jobs) == len(points) == len(trace) == POINTS and
            len(scores) == steps*POINTS and "G01_OUTSIDE_PREFILL" not in lines, name+" counts")
    all_ids = []
    for i, (prompt, job, point, dispatch) in enumerate(zip(prompts, jobs, points, trace)):
        length = (i+1)*STRIDE
        require(prompt["physical_ids"] == tokens[:length] and prompt["physical_ids_sha256"] ==
                id_hash(tokens[:length]), name+" prefix")
        require(point["point"] == i and job["prompt_tokens"] == point["prompt_tokens"] == length
                and job["cached_tokens"] == point["cached_tokens"] == i*STRIDE and
                job["prefill_tokens"] == point["prefill_tokens"] == STRIDE and job["prefill_calls"] == 1
                and point["restore_method"] == ("snapshot" if i else "none")
                and point["replayed_tokens"] == job["checkpoint_replayed_tokens"] == 0
                and job["checkpoint_replay_calls"] == 0 and (job["checkpoint_restore_ns"] > 0) == bool(i),
                name+" restore")
        out = job["output_ids"]
        require(job["finish"] == "length" and job["mtp_drafted_tokens"] == job["mtp_accepted_tokens"] == 0
                and job["decode_calls"] == job["output_tokens"] == point["output_tokens"] == len(out) == steps
                and all(type(k) is int and 0 <= k < 248320 for k in out), name+" output")
        if mode == "corpus":
            require(out == tokens[length:length+steps], "held-out stream")
        all_ids.extend(out)
        ext = int(arm != "base")
        require(len(dispatch) == 13 and all(type(x) is int and x >= 0 for x in dispatch)
                and dispatch[:7] == [length, 1, i*STRIDE, STRIDE, 262273, ext, int(i < 4 or ext)]
                and dispatch[7] <= 36 and dispatch[8] <= 48 and sum(dispatch[9:]) <= 96, name+" route")
        for j, k in enumerate(out):
            validate_score(scores[i*steps+j], length, j, k)
    require(id_hash(all_ids) == HASHES[mode], "continuation changed")
    return dict(dispatch=trace, scores=scores)


def review(root, expected):
    require(digest(root/"plan.json") == expected, "plan hash")
    plan = read(root/"plan.json")
    dest = Path(plan["predecessor_release"]).parent.parent / plan["label"]
    require(plan["label"] == LABEL and plan["work"] == commands(dest, plan["model_assets"]["qwen_q4"]["path"]),
            "scope")
    require(digest(root/"bench") == plan["assets"]["bench"]["sha256"], "bench")
    path = (root.parent/PARENT if root == dest else root.parent.parent/PARENT/"remote")/"tokens.json"
    require(digest(path) == INPUT == plan["tokens_sha256"], "token file")
    tokens = read(path)
    require(len(tokens) == 20480, "corpus length")
    results = {}
    for step in plan["work"]:
        name = step["name"]
        cmd, code = (read(root/f"{name}-{s}.json") for s in ("command", "exit"))
        env = dict(PATH="/usr/bin:/bin", LANG="C", LC_ALL="C", LD_LIBRARY_PATH="/opt/rocm/lib",
                   TMPDIR=str(dest), **step["env"])
        require(cmd == dict(argv=step["argv"], env=env) and code["actual_exit_code"] == 0 and
                not code["error"] and code["peak_cpu_mc"] <= 100000, name+" exit")
        if name in ORDER:
            results[name] = inspect(list(map(json.loads, (root/(name+".jsonl")).read_bytes().splitlines())),
                                    (root/(name+".stderr")).read_text().splitlines(), tokens, name)
    return results


if __name__ == "__main__":
    print(json.dumps(review(Path(sys.argv[1]), sys.argv[2]), sort_keys=True))
