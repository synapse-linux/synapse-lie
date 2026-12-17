#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Standalone bounded audit of original cold prefixes and automatic RAM reuse."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_bytes())


def digest(rows):
    return sha256(struct.pack(f"<{len(rows)}i", *rows)).hexdigest()


def audit(log, lines, corpus, expected):
    def events(name):
        return [r for r in log if r["event"] == name]

    require(log[-1] == dict(event="complete", exit_code=0), "incomplete probe")
    identity, = events("identity")
    ready, = events("core_ready")
    require(identity == expected and ready["scheduler_policy"] == identity["scheduler_policy"]
            == "cold-exclusive" and identity["cache_policy"] == "ram"
            and identity["cache_budget_mode"] == "auto" and not identity["live_session_cache"]
            and not identity["synthetic"], "unexpected driver or cache")
    seed, replay = events("sample")
    require(seed["warmup"] and not replay["warmup"] and seed["users"] == replay["users"] == 8,
            "wrong cohorts")
    jobs, inputs = events("job"), events("input")
    require(len(jobs) == len(inputs) == 16, "missing rows")
    answer = []
    for i, (job, row) in enumerate(zip(jobs, inputs, strict=True)):
        u = i % 8
        length = 6144 if i < 8 else 8192
        ids = corpus[u*8192:u*8192+length]
        require(job["user"] == row["user"] == u and row["physical_ids"] == ids
                and row["physical_ids_sha256"] == digest(ids) and len(ids) == length, "prompt drift")
        cached = job["cached_tokens"]
        require(job["prompt_tokens"] == length == job["prefill_tokens"]+cached
                and not (job["live_cached_tokens"] or job["ssd_cached_tokens"]
                         or job["checkpoint_replayed_tokens"]) and (not cached or i >= 8),
                "cache source")
        limit = 1 if i < 8 else 128
        require(0 <= job["output_tokens"] == len(job["output_ids"]) <= limit and
                (job["finish"] == "stop" or
                 (job["finish"] == "length" and job["output_tokens"] == limit)), "invalid output")
        if i >= 8:
            answer.append(dict(cached=cached, computed=job["prefill_tokens"],
                               calls=job["prefill_calls"], output=digest(job["output_ids"])))
    require([line for line in lines if line.startswith("G01_RAM ")] ==
            ["G01_RAM seed 8 6144 1", "G01_RAM replay 8 8192 128"], "driver order")
    require(not any("trace-error" in line or "G01_STATE unavailable" in line for line in lines),
            "missing probe evidence")
    return answer


def review(root, pin):
    require(sha256((root/"plan.json").read_bytes()).hexdigest() == pin, "plan")
    plan = read(root/"plan.json")
    binary = plan["assets"]["probe"]
    require(sha256((root/"probe").read_bytes()).hexdigest() == binary["sha256"], "diagnostic")
    results = {}
    for step in plan["work"]:
        name = step["name"]
        env = dict(PATH="/usr/bin:/bin", LANG="C", LC_ALL="C", LD_LIBRARY_PATH="/opt/rocm/lib")
        env.update(step["env"])
        require(read(root/(name+"-command.json")) == dict(argv=step["argv"], env=env)
                and step["argv"][0] == binary["path"]
                and read(root/(name+"-exit.json"))["actual_exit_code"] == 0, "command")
        if name == "preflight-probe":
            require(read(root/(name+".stdout")) == binary["identity"], "masked identity")
            continue
        _, arm, group, _ = name.split("-")
        source = root/(group+".json")
        require(sha256(source.read_bytes()).hexdigest() ==
                plan["qualification"]["groups"][group]["sha256"], "input hash")
        mode = "ar" if arm == "ar" else "mtp"
        expected = dict(plan["expected"]["q2-"+mode]["identity"], build_id=binary["identity"]["build_id"])
        log = [json.loads(row) for row in (root/(name+".jsonl")).read_bytes().splitlines()]
        results[name] = audit(log, (root/(name+".stderr")).read_text().splitlines(), read(source), expected)
    require(len(results) == 6, "trial count")
    return dict(plan_sha256=pin, trials=results)


if __name__ == "__main__":
    print(json.dumps(review(Path(sys.argv[1]), sys.argv[2]), sort_keys=True))
