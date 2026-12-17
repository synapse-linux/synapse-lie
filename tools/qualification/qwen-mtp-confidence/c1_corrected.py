# SPDX-License-Identifier: MIT
"""Same Q2 C8 observer and AR settings with one physical 8K request per process."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
import sys

TASKS = ("sort", "filter", "deduplicate", "join", "prefix", "trace", "paths", "order")
SOURCE = "0ab46ec7976525b1dc2d2da02e0787a403a32f9b41241183879329891910ccd8"
WIDTH = 8192
COHORT = "q2-ar-corrected-probe"


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def physical(ids):
    check(len(ids) == WIDTH and all(type(t) is int and 0 <= t < 248320 for t in ids), "physical 8192")
    return sha256(struct.pack("<8192i", *ids)).hexdigest()


def commands(source, dest):
    """Preserve flags, seed, cache policy and scheduler. C1 rejects cohort-only CLI options."""
    step, = [v for v in source["work"] if v["name"] == COHORT]
    check(source["work"][0]["name"] == "preflight-probe" and "--mtp" not in step["argv"], "source scope")
    jobs = [deepcopy(source["work"][0])]
    for task in TASKS:
        job = deepcopy(step)
        job["name"] = task
        argv = job["argv"]
        check(argv[argv.index("--users")+1] == "8", "cohort width")
        argv[argv.index("--users")+1] = "1"
        argv.remove("--report-output-drift")
        for flag in ("--cohort-length", "--cohort-stride"):
            i = argv.index(flag)
            check(argv[i+1] == "8192", "cohort shape")
            del argv[i:i+2]
        argv[argv.index("--tokens-file")+1] = str(dest/(task+".json"))
        argv[argv.index("--output")+1] = str(dest/(task+".jsonl"))
        argv.extend(["--scheduler", "cold-exclusive"])
        jobs.append(job)
    return jobs


def parts(lines):
    """Preserve role, layer, dimensions and digest separately."""
    rows = {}
    ready = False
    for line in lines:
        if line.startswith("G01_PART "):
            _, index, role, layer, *shape, h = line.split()
            key = int(role), int(layer)
            check(not ready and int(index) == len(rows) and key not in rows and
                  re.fullmatch("[0-9a-f]{64}", h), "invalid state witness")
            rows[key] = (tuple(map(int, shape)), h)
        if line.startswith("G01_HC "):
            check(not ready and len(rows) == 128 and line.split()[-1] == rows[2, 0][1], "state or logits")
            ready = True
    check(ready, "missing prefill state")
    return rows


def trace(lines):
    check("G01_HTTP trace-error" not in lines, "trace gap")
    events = [list(map(int, s.split()[2:])) for s in lines if s.startswith("G01_HTTP trace ")]
    check(all(e[0] == i and len(e) == 8 and e[2:5] == [0, 1, 1] and e[-1] == 0
              for i, e in enumerate(events, 1)), "dropped event or foreign row")
    check([e[1] for e in events[:11]] == [0, 12]+[1, 2]*4+[13], "cold interval")
    for pos in range(4):
        begin, end = events[2+pos*2:4+pos*2]
        check(begin[5:7] == [pos*2048, 2048] and end[5:7] == [(pos+1)*2048, 2048], "chunk order")
    check(events[10][5] == WIDTH and events[-1][1] == 11 and
          [e[1] for e in events[11:-1]] == [3, 4]*((len(events)-12)//2), "decode interval")
    calls = [list(map(int, s.split()[1:])) for s in lines if s.startswith("G01_CHUNK ")]
    check([v[:2] for v in calls] == [[i*2048, 0] for i in range(1, 5)], "provider prefixes")
    return calls


def inspect(rows, lines, tokens, identity):
    def one(name):
        item, = (r for r in rows if r["event"] == name)
        return item
    ident, ready, source, job, end = map(one, ("identity", "core_ready", "input", "job", "complete"))
    check(identity.items() <= ident.items() and ready["scheduler_policy"] == "cold-exclusive" and
          rows[-1] == end and end["exit_code"] == 0, "core identity")
    pin = physical(tokens)
    check(source["physical_ids"] == tokens and source["physical_ids_sha256"] == pin and
          job["prompt_tokens"] == WIDTH and job["prefill_calls"] == 4 and
          job["mtp_drafted_tokens"] == job["mtp_accepted_tokens"] == job["cached_tokens"] == 0,
          "input, MTP or cache")
    ids = job["output_ids"]
    check(len(ids) == job["output_tokens"] <= 128 and all(type(t) is int and 0 <= t < 248320 for t in ids)
          and job["finish"] in ("stop", "length"), "invalid generation")
    calls = trace(lines)
    state = parts(lines)
    check(state[1, 0][1] == pin and state[2, 0][0][-1] == 248320*4, "frontier")
    return dict(input=pin, logits=state[2, 0][1], ids=ids, finish=job["finish"], calls=calls)


def audit(root, key):
    plan = read(root/"plan.json")
    dest = Path(plan["predecessor_release"]).parent.parent / plan["label"]
    check(digest(root/"plan.json") == key and plan["source_plan"] == SOURCE and
          digest(root/"tokens.json") == plan["tokens_sha256"], "plan identity")
    ids = read(root/"tokens.json")
    check(len(ids) == len(TASKS)*WIDTH and [v["name"] for v in plan["work"]] ==
          ["preflight-probe", *TASKS], "work scope")
    results = {}
    for i, step in enumerate(plan["work"], -1):
        name = step["name"]
        cmd, code = (read(root/f"{name}-{s}.json") for s in ("command", "exit"))
        env = dict(PATH="/usr/bin:/bin", LANG="C", LC_ALL="C", LD_LIBRARY_PATH="/opt/rocm/lib",
                   **step["env"])
        check(cmd == dict(argv=step["argv"], env=env) and code["actual_exit_code"] == 0 and
              not code["error"] and code["peak_cpu_mc"] <= 100000, name+" command")
        if i >= 0:
            tokens = read(root/(name+".json"))
            check(tokens == ids[i*WIDTH:(i+1)*WIDTH], name+" slice")
            results[name] = inspect(list(map(json.loads, (root/(name+".jsonl")).read_bytes().splitlines())),
                                    (root/(name+".stderr")).read_text().splitlines(), tokens, plan["expected"])
    return dict(plan_sha256=key, results=results)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1]), sys.argv[2]), sort_keys=True))
