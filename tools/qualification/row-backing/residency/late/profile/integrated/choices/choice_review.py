#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay incremental Q4 sampling diagnostics. No throughput estimates."""
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys

BUILD = "170342c0c79bd8e4c1351de22c1714d57807be68"
PARENT = "g01-q4-profile-routing-20261217-r1"
INPUT = "c360a9abfa70de9670e28497b91a44b289b586a8be790b6ae1e82ed8f92546c9"
SWITCH = "LIE_DIAG_QWEN_Q4_PREFILL_20K"
ORDER = ("base-a", "trial-a", "fifth", "sixth", "trial-b", "base-b")
ONLY = {"fifth": 5, "sixth": 6}
COLUMNS = (11, 1789, 248068, 248046)
CHUNK = 2048
GEN = 128
PREFIX = 7


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def id_hash(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest()


def commands(dest, model):
    masked = dict(HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1", CUDA_VISIBLE_DEVICES="-1")
    bench = str(dest/"bench")
    steps = [dict(argv=[bench, "--build-info"], timeout_s=15, env=masked, name="preflight-bench")]
    for name in ORDER:
        env = dict(LIE_BENCH_FORCE_SNAPSHOT="1")
        if not name.startswith("base"):
            env[SWITCH] = "1"
        if name in ONLY:
            env["G01_ONLY_LATE_CHUNK"] = str(ONLY[name])
        args = [bench, "--suite", "corpus-walk-core", "--model", model, "--tokens-file",
                str(dest.parent/PARENT/"tokens.json"), "--ctx-alloc", "262273", "--ctx-start", "2048",
                "--ctx-max", "12288" if name in ONLY else "20480", "--step-incr", "2048",
                "--prefill-chunk", "2048", "--rope-scaling", "yarn2", "--gen-tokens", "128",
                "--users", "1", "--warmups", "0", "--repetitions", "1", "--ignore-eos",
                "--kv-live-session-cache", "off", "--kv-cache-ram-mb", "0", "--restore", "auto",
                "--timeout-ms", "180000", "--output", str(dest/(name+".jsonl"))]
        steps.append(dict(name=name, env=env, argv=args, timeout_s=210))
    return steps


def decode_score(row):
    """Recover the C float values serialized with %.9g before comparing to double log Z."""
    require(len(row) == 15, "score layout")
    decoded = list(row)
    for k in (5, 6, 8, 9, 10, 11, 13):
        value, = struct.unpack("<f", struct.pack("<f", row[k]))
        require(math.isfinite(value) and float(format(value, ".9g")) == row[k], "float round trip")
        decoded[k] = value
    return decoded


def validate_score(row, i, j, chosen, target):
    require(len(row) == 15 and row[:4] == [i, j, chosen, chosen] and
            all(type(k) is int for k in row[:5]) and 0 <= row[4] < 248320 and row[4] != chosen
            and re.fullmatch("[0-9a-f]{64}", row[14]), "misaligned score")
    require(row[12] == target and all(math.isfinite(x) for x in row[5:14]) and
            row[7] >= row[5] >= row[6] and (target or row[13] == 0), "invalid logits")
    for token, score in zip((*COLUMNS, target), (*row[8:12], row[13])):
        if token:
            require(score == row[5] if token == chosen else score <= row[6], "choice order")
    if target in COLUMNS:
        require(row[13] == row[8+COLUMNS.index(target)], "incorrect held-out score")


def inspect(rows, lines, tokens, name):
    n = 6 if name in ONLY else 10

    def events(key, count):
        found = [r for r in rows if r["event"] == key]
        require(len(found) == count, name+" "+key)
        return found

    def trace(key, count):
        found = [json.loads(v.split(" ", 1)[1]) for v in lines if v.startswith("G01_"+key+" ")]
        require(len(found) == count, name+" "+key)
        return found

    ident, = events("identity", 1)
    end, = events("complete", 1)
    expect = dict(build_id=BUILD, execution="shared-reactive-core", mode="ar", mtp_model="",
                  users=1, context_capacity=262273, rope_scaling="yarn2", prefill_chunk=CHUNK,
                  warmups=0, repetitions=1, eos_policy="ignore", output_limit=GEN,
                  input_kind="physical-tokens", measurement_contract="core-corpus-walk-v2",
                  cache_policy="off", prefix_cache_bytes=0, live_session_cache=False)
    require(expect.items() <= ident.items() and ident["generation"]["temperature"] == 0 and
            end["exit_code"] == 0 and end == rows[-1], name+" identity")
    require("G01_OUTSIDE_PREFILL" not in lines and
            trace("COUNT", 1) == [[n*GEN, n*GEN, 0, 0, 0]], name+" scope")
    scores = [decode_score(row) for row in trace("SCORE", n*PREFIX)]
    result = []
    for i, (prompt, job, point, dispatch) in enumerate(zip(
            events("input", n), events("job", n), events("walk_point", n), trace("PREFILL", n))):
        length = (i+1)*CHUNK
        ids = tokens[:length]
        require(prompt["physical_ids"] == ids and prompt["physical_ids_sha256"] == id_hash(ids),
                name+" input")
        require(point["point"] == i and job["prompt_tokens"] == point["prompt_tokens"] == length
                and job["cached_tokens"] == point["cached_tokens"] == i*CHUNK and
                job["prefill_tokens"] == point["prefill_tokens"] == CHUNK and job["prefill_calls"] == 1
                and point["restore_method"] == ("snapshot" if i else "none")
                and point["replayed_tokens"] == job["checkpoint_replayed_tokens"] == 0
                and job["checkpoint_replay_calls"] == 0 and (job["checkpoint_restore_ns"] > 0) == bool(i),
                name+" checkpoint")
        out = job["output_ids"]
        require(job["finish"] == "length" and job["mtp_drafted_tokens"] == job["mtp_accepted_tokens"] == 0
                and job["decode_calls"] == job["output_tokens"] == point["output_tokens"] == len(out) == GEN
                and all(type(k) is int and 0 <= k < 248320 for k in out), name+" output")
        ext = name.startswith("trial") or (name in ONLY and (i < 4 or i+1 == ONLY[name]))
        require(len(dispatch) == 13 and all(type(k) is int and k >= 0 for k in dispatch) and
                dispatch[:7] == [length, 1, i*CHUNK, CHUNK, 262273, int(ext), int(i < 4 or ext)]
                and dispatch[7] <= 36 and dispatch[8] <= 48 and sum(dispatch[9:]) <= 96, name+" route")
        prefix = scores[i*PREFIX:(i+1)*PREFIX]
        for j, score in enumerate(prefix):
            target = tokens[length] if not j and 4 <= i < 9 else 0
            validate_score(score, i, j, out[j], target)
        result.append(dict(tokens=length, output=id_hash(out), dispatch=dispatch, scores=prefix))
    return result


def review(root, expected):
    require(digest(root/"plan.json") == expected, "plan hash")
    plan = read(root/"plan.json")
    dest = Path(plan["predecessor_release"]).parent.parent / plan["label"]
    require(plan["work"] == commands(dest, plan["model_assets"]["qwen_q4"]["path"]), "commands")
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
