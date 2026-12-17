#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Two C1 direct-core chat controls at the first disputed Q4 block."""
import hashlib
import json
from pathlib import Path
import struct
import sys


TASKS = ("exact_recall", "structured_math")
ORDER = ("exact_recall-base", "exact_recall-trial", "structured_math-trial", "structured_math-base")
LIMIT = {"exact_recall": 8, "structured_math": 15}


def fixture(task):
    start, tail, instruction = {
        "exact_recall": ("Record the case label VIOLET-42.",
                         "The log ends here and there are no more entries to read\n",
                         "Return the case label exactly. Output only the label, with no punctuation around it."),
        "structured_math": ("There are 17 boxes containing 23 brass washers each. Remove 29 individual washers.",
                            "End\n", "Answer only with a JSON object with the single key remaining and its integer value."),
    }[task]
    log = "".join(f"Log entry {i}: the lamps are blue, the gate is open, and the river is quiet.\n"
                  for i in range(429))
    return dict(messages=[dict(role="user", content=start + "\n" + log + tail + instruction)])


def ids_hash(tokens):
    return hashlib.sha256(struct.pack(f"<{len(tokens)}i", *tokens)).hexdigest()


def command(source, root, name):
    task, variant = name.split("-")
    env = source["work"][1]["env"].copy()
    env["LIE_BENCH_FORCE_SNAPSHOT"] = "1"
    env["G01_Q4_PROFILE_20K"] = str(int(variant == "trial"))
    return dict(name=name, env=env, timeout_s=150, argv=[
        source["assets"]["bench"]["path"], "--suite", "corpus-walk-core", "--model",
        source["model_assets"]["qwen_q4"]["path"],
        "--tokens-file", str(root / (task + ".json")), "--ctx-alloc", "262273",
        "--ctx-start", "10240", "--ctx-max", "10240", "--step-incr", "2048",
        "--prefill-chunk", "2048", "--rope-scaling", "yarn2", "--restore", "auto",
        "--gen-tokens", str(LIMIT[task]), "--ignore-eos",
        "--users", "1", "--warmups", "0", "--repetitions", "1",
        "--kv-live-session-cache", "off", "--kv-cache-ram-mb", "0",
        "--timeout-ms", "120000", "--output", str(root / (name + ".jsonl")),
    ])


def check(ok, name):
    if not ok:
        raise ValueError(name)


def review(root, expected):
    def read(name):
        return json.loads((root / name).read_bytes())

    check(hashlib.sha256((root / "plan.json").read_bytes()).hexdigest() == expected, "plan")
    plan = read("plan.json")
    target = Path(plan["predecessor_release"]).parent.parent / plan["label"]
    check(plan["work"][1:] == [command(plan, target, k) for k in ORDER], "scope")
    result = {}
    for step in plan["work"][1:]:
        name = step["name"]
        task, arm = name.split("-")
        cmd, code = read(name + "-command.json"), read(name + "-exit.json")
        check(step["argv"] == cmd["argv"] and step["env"].items() <= cmd["env"].items() and
              code["actual_exit_code"] == 0 and not code["error"], name + " execution")
        check(ids_hash(read(task + ".json")) == plan["qualification"]["prompts"][task], "task changed")
        rows = list(map(json.loads, (root / (name + ".jsonl")).read_bytes().splitlines()))

        def one(kind):
            row, = (r for r in rows if r["event"] == kind)
            return row

        ident, inp, job = map(one, ("identity", "input", "job"))
        fields = dict(build_id=plan["assets"]["bench"]["identity"]["build_id"], mode="ar",
                      suite="corpus-walk-core", users=1, warmups=0, repetitions=1,
                      input_kind="physical-tokens", output_limit=LIMIT[task], eos_policy="ignore",
                      ctx_start=10240, ctx_max=10240, frontier_count=1,
                      context_capacity=262273, rope_scaling="yarn2", prefill_chunk=2048,
                      live_session_cache=False, prefix_cache_bytes=0)
        check(fields.items() <= ident.items() and one("complete")["exit_code"] == 0, "identity")
        check(len(inp["physical_ids"]) == job["prefill_tokens"] == job["prompt_tokens"] == 10240
              and ids_hash(inp["physical_ids"]) == inp["physical_ids_sha256"] ==
              plan["qualification"]["prompts"][task], "template")
        check(job["cached_tokens"] == job["mtp_drafted_tokens"] == job["mtp_accepted_tokens"] == 0
              and len(job["output_ids"]) == job["output_tokens"] == LIMIT[task]
              and job["finish"] == "length" and one("walk_point")["restore_method"] == "none", "job")
        lines = (root / (name + ".stderr")).read_text().splitlines()
        calls = [json.loads(s.split(" ", 1)[1]) for s in lines if s.startswith("G01_PROFILE ")]
        profile = [[i*2048, 0, 0, 1, 31, 36, 47, 48, 0] for i in range(5)]
        if arm == "base":
            profile[-1] = [8192] + [0]*8
        check(calls == profile, name + " profile")
        result[name] = dict(ids=job["output_ids"], finish=job["finish"], input=inp["physical_ids_sha256"],
                            last_chunk=calls[-1])
    return result


if __name__ == "__main__":
    print(json.dumps(review(Path(sys.argv[1]), sys.argv[2]), sort_keys=True))
