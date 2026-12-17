# SPDX-License-Identifier: MIT
"""Audit the submitted prefill profiles before grading freely generated responses."""
import hashlib
import json
from pathlib import Path
import struct
import sys

from matched_review import BUILD, ARMS, digest, read, require

ORDER = ("exact_recall-base", "exact_recall-wide", "structured_math-wide", "structured_math-base")


def work(dest, model):
    jobs = [dict(name="preflight-bench", argv=[str(dest/"bench"), "--build-info"], timeout_s=15,
                 env=dict(HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1", CUDA_VISIBLE_DEVICES="-1"))]
    for name in ORDER:
        task, arm = name.split("-")
        jobs.append(dict(name=name, env=ARMS[arm], timeout_s=210, argv=[
            str(dest/"bench"), "--suite", "core", "--model", model, "--model-id", "g01-original-qwen",
            "--chat-file", str(dest/(task+".json")), "--thinking", "off",
            "--ctx-alloc", "262273", "--prefill-chunk", "2048", "--rope-scaling", "yarn2",
            "--users", "1", "--warmups", "0", "--repetitions", "1",
            "--kv-live-session-cache", "off", "--kv-cache-ram-mb", "0",
            "--timeout-ms", "180000", "--output", str(dest/(name+".jsonl"))]))
    return jobs


def check_trace(lines, arm):
    require("G01_OUTSIDE_PREFILL" not in lines and not any(l.startswith("G01_MATCH ") for l in lines),
            "unexpected decode intervention")
    traces = [json.loads(v.split(" ", 1)[1]) for v in lines if v.startswith("G01_PREFILL ")]
    require(len(traces) == 7, "seven prefill calls")
    for pos, event in enumerate(traces):
        early, wide = pos < 4, arm == "wide"
        require(event[:7] == [(pos+1)*2048, 1, pos*2048, 2048, 262273, int(wide), int(early or wide)],
                "prefill selector")
        require(event[7:] == [36 if early else 0, 47 if early else 0, 96 if early or wide else 0, 0, 0, 0],
                "panel, HC or wide-down mismatch")
    return traces


def inspect_chat(rows, lines, arm, pin):
    def one(tag):
        row, = [v for v in rows if v["event"] == tag]
        return row
    ident, prompt, job, end = map(one, ("identity", "input", "job", "complete"))
    expect = dict(build_id=BUILD, execution="shared-reactive-core", mode="ar", mtp_model="",
                  suite="core", users=1, context_capacity=262273, rope_scaling="yarn2",
                  prefill_chunk=2048, warmups=0, repetitions=1, eos_policy="stop", output_limit=64,
                  input_kind="chat-messages", reasoning_mode="off", cache_policy="off",
                  prefix_cache_bytes=0, live_session_cache=False)
    require(expect.items() <= ident.items() and ident["generation"]["temperature"] == 0
            and end == rows[-1] and end["exit_code"] == 0, "identity")
    seq = prompt["physical_ids"]
    require(len(seq) == job["prompt_tokens"] == 14336 and
            hashlib.sha256(struct.pack("<14336i", *seq)).hexdigest() == prompt["physical_ids_sha256"] == pin,
            "rendered tokens")
    require(job["cached_tokens"] == job["mtp_accepted_tokens"] == job["mtp_drafted_tokens"] == 0
            and job["prefill_calls"] == 7, "cache or MTP")
    ids = job["output_ids"]
    require(len(ids) == job["output_tokens"] <= 64 and
            all(type(t) is int and 0 <= t < 248320 for t in ids) and
            job["finish"] in ("stop", "length"), "invalid result")
    return dict(ids=ids, finish=job["finish"], input_sha256=pin, route=check_trace(lines, arm))


def audit(root, key):
    plan = read(root/"plan.json")
    dest = Path(plan["predecessor_release"]).parent.parent / plan["label"]
    require(digest(root/"plan.json") == key and digest(root/"bench") == plan["assets"]["bench"]["sha256"]
            and plan["work"] == work(dest, plan["model_assets"]["qwen_q4"]["path"]), "job list")
    results = {}
    for step in plan["work"]:
        name = step["name"]
        cmd, code = (read(root/f"{name}-{s}.json") for s in ("command", "exit"))
        env = dict(PATH="/usr/bin:/bin", LANG="C", LC_ALL="C", LD_LIBRARY_PATH="/opt/rocm/lib",
                   TMPDIR=str(dest), **step["env"])
        require(cmd == dict(argv=step["argv"], env=env) and code["actual_exit_code"] == 0 and
                not code["error"] and code["peak_cpu_mc"] <= 100000, name+" exit")
        if name in ORDER:
            task, arm = name.split("-")
            require(digest(root/(task+".json")) == plan[task+"_sha256"], "request")
            results[name] = inspect_chat(list(map(json.loads, (root/(name+".jsonl")).read_bytes().splitlines())),
                                         (root/(name+".stderr")).read_text().splitlines(), arm,
                                         plan["qualification"]["prefixes"][task])
    return results


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1]), sys.argv[2]), sort_keys=True))
