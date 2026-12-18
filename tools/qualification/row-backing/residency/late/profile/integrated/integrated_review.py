#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Audit the integrated Q4 PP-only switch without using diagnostic rates."""
import gzip
import hashlib
import json
from pathlib import Path
import struct
import sys

SWITCH = "LIE_DIAG_QWEN_Q4_PREFILL_20K"
PARENT = "g01-q4-profile-routing-20261217-r1"
BUILD = "d4b7a1403c06afbb8e5f99405312c02d4699de9d"
INPUT = "393203373d5a8bf9408be4f6982a93d8204fe3c8f48c5fd5e77240db52101f58"
PROMPTS = dict(exact_recall="36d0d08647b53fa333d36333781dc5a29af488f3102571a792062cb153825e4b",
               structured_math="d2afac024c45cc0f390c77a9ff353e73d31d4433979d8b67947238fa8ae4d491")
CROSS = ("ar-base", "ar-trial", "mtp-trial", "mtp-base")
ORDER = tuple([f"probe-{arm}" for arm in CROSS] +
              [f"walk-{arm}-a" for arm in CROSS] +
              [f"walk-{arm}-b" for arm in reversed(CROSS)] +
              [f"exact_recall-{arm}" for arm in CROSS] +
              [f"structured_math-{arm}" for arm in reversed(CROSS)])


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def commands(dest, model):
    masked = dict(HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1", CUDA_VISIBLE_DEVICES="-1")
    steps = []
    for name in ORDER:
        kind, mode, arm, *_ = name.split("-")
        chat = kind in PROMPTS
        app = "probe" if kind == "probe" else "bench"
        if name in ("probe-ar-base", "walk-ar-base-a"):
            steps.append(dict(argv=[str(dest/app), "--build-info"], timeout_s=15,
                              env=masked, name="preflight-"+app))
        args = [str(dest/app), "--suite", "core" if chat else "corpus-walk-core", "--model", model]
        if chat:
            args += ["--model-id", "g01-original-qwen", "--chat-file", str(dest/(kind+".json")),
                     "--thinking", "off"]
        else:
            args += ["--tokens-file", str(dest.parent/PARENT/"tokens.json"),
                     "--ctx-start", "10240", "--ctx-max", "10240", "--step-incr", "2048",
                     "--gen-tokens", "128", "--ignore-eos", "--restore", "auto"]
        args += ["--ctx-alloc", "262273", "--prefill-chunk", "2048", "--rope-scaling", "yarn2",
                 "--users", "1", "--warmups", "0", "--repetitions", "1",
                 "--kv-live-session-cache", "off", "--kv-cache-ram-mb", "0",
                 "--timeout-ms", "180000", "--output", str(dest/(name+".jsonl"))]
        if mode == "mtp":
            args.append("--mtp")
        steps.append(dict(name=name, env={SWITCH: "1"} if arm == "trial" else {},
                          argv=args, timeout_s=210))
    return steps


def counters(lines, arm):
    require("G01_OUTSIDE_PREFILL" not in lines, "selector outside prefill")
    rows = [json.loads(v.split(" ", 1)[1]) for v in lines if v.startswith("G01_PREFILL ")]
    require(len(rows) == 5, "expected five PP submissions")
    for i, row in enumerate(rows):
        require(len(row) == 13 and all(type(x) is int and x >= 0 for x in row), "counter layout")
        require(row[:7] == [2048*(i+1), 1, 2048*i, 2048, 262273,
                            int(arm == "trial"), int(i < 4 or arm == "trial")], "profile selection")
        require(row[7] <= 36 and row[8] <= 48 and sum(row[9:]) <= 96, "dispatch limits")
    return rows


def inspect(rows, lines, name, model):
    kind, mode, arm, *_ = name.split("-")
    chat = kind in PROMPTS

    def one(tag):
        row, = [v for v in rows if v["event"] == tag]
        return row

    ident, prompt, job, end = map(one, ("identity", "input", "job", "complete"))
    expect = dict(build_id=BUILD, execution="shared-reactive-core", mode=mode,
                  mtp_model=model if mode == "mtp" else "", users=1, context_capacity=262273,
                  rope_scaling="yarn2", prefill_chunk=2048, warmups=0, repetitions=1,
                  eos_policy="stop" if chat else "ignore", output_limit=20 if chat else 128,
                  input_kind="chat-messages" if chat else "physical-tokens",
                  cache_policy="off", prefix_cache_bytes=0, live_session_cache=False)
    require(expect.items() <= ident.items() and ident["generation"]["temperature"] == 0 and
            end["exit_code"] == 0 and end == rows[-1], name+" identity")
    ids = prompt["physical_ids"]
    sha = hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()
    require(sha == prompt["physical_ids_sha256"] and job["prompt_tokens"] == len(ids)
            and job["cached_tokens"] == 0, name+" input")
    out = job["output_ids"]
    require(len(out) == job["output_tokens"] and all(type(i) is int and 0 <= i < 248320 for i in out),
            name+" output")
    drafted, accepted = job["mtp_drafted_tokens"], job["mtp_accepted_tokens"]
    require(0 <= accepted <= drafted and (mode == "mtp" or drafted == 0), name+" MTP counts")
    row = dict(input_sha256=sha, prompt=len(ids), output_sha256=hashlib.sha256(
        struct.pack(f"<{len(out)}i", *out)).hexdigest(), tokens=len(out), finish=job["finish"],
        calls=job["decode_calls"], drafted=drafted, accepted=accepted, prefill_calls=job["prefill_calls"])
    if kind != "probe":
        require(not any(l.startswith("G01_") for l in lines), "instrumented client")
    if chat:
        require(ident["reasoning_mode"] == "off" and len(out) <= 20, "chat budget")
        row.update(matches_template=sha == PROMPTS[kind], natural_stop=job["finish"] == "stop")
        return row
    point = one("walk_point")
    require(sha == INPUT and len(ids) == 10240 and len(out) == 128 and job["finish"] == "length"
            and ident["measurement_contract"] == "core-corpus-walk-v2" and
            point["restore_method"] == "none" and point["replayed_tokens"] == 0 and
            point["prefill_tokens"] == job["prefill_tokens"] == 10240 and
            point["decode_ns"] == job["checkpoint_decode_ns"] > 0 and
            point["prefill_ns"] == job["checkpoint_prefill_ns"] > 0 and
            (drafted > 0 if mode == "mtp" else job["decode_calls"] == 128), name+" walk")
    if kind == "probe":
        row["dispatch"] = counters(lines, arm)
    else:
        row.update(pp_ns=point["prefill_ns"], tg_ns=point["decode_ns"])
    return row


def review(root, expected):
    require(digest(root/"plan.json") == expected, "plan hash")
    plan = read(root/"plan.json")
    dest = Path(plan["predecessor_release"]).parent.parent / plan["label"]
    model = plan["model_assets"]["qwen_q4"]["path"]
    require(plan["work"] == commands(dest, model), "commands")
    require(digest(root/"bench") == plan["assets"]["bench"]["sha256"], "bench")
    probe = plan["assets"]["probe"]
    with gzip.open(root/"probe.gz", "rb") as stream:
        image = stream.read(probe["bytes"] + 1)
    require(len(image) == probe["bytes"] and hashlib.sha256(image).hexdigest() == probe["sha256"],
            "probe")
    for task in PROMPTS:
        require(digest(root/(task+".json")) == plan["inputs"][task]["sha256"], task)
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
                                    (root/(name+".stderr")).read_text().splitlines(), name, model)
    return results


if __name__ == "__main__":
    print(json.dumps(review(Path(sys.argv[1]), sys.argv[2]), sort_keys=True))
