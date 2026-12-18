# SPDX-License-Identifier: MIT
"""Review a Q4 gate/down crossover independently of the observer."""
import hashlib
import json
import math
from pathlib import Path
import re
import sys

from matched_review import INPUT, commands, digest, inspect, read, require
from capture import unpack

SAMPLES = {"base": "base.bin", "gate": "gate.bin", "down": "down.bin", "wide": "trial.bin"}


def jobs(dest, model):
    original = {row["name"]: row for row in commands(dest, model)}
    work = [original["preflight-bench"]]
    for name, file in SAMPLES.items():
        template = original["base-a" if name == "base" else "wide"]
        argv = template["argv"].copy()
        argv[argv.index("--tokens-file")+1] = str(dest/"tokens.json")
        argv[-1] = str(dest/(name+".jsonl"))
        work.append(dict(template, name=name, argv=argv,
                         env=dict(template["env"], G01_FACTOR=name, G01_EXPERT_SAMPLE=file)))
    return work


def signature(scores):
    return hashlib.sha256("".join(item[10] for item in scores).encode("ascii")).hexdigest()


def check_path(name, lines, result):
    half, tiled = int(name in ("gate", "wide")), int(name in ("down", "wide"))
    paths = [json.loads(v[9:]) for v in lines if v.startswith("G01_PATH ")]
    expect = [[prefix, layer, half, tiled] for prefix in range(8192, 18432, 2048)
              for layer in range(48)]
    require([p[:4] for p in paths] == expect and all(len(p) == 5 and p[4] in (0, half) for p in paths)
            and paths[0][4] == half, name+" gate sequence")
    for route in result["dispatch"][4:]:
        require(route[7:] == [0, 0, 96*tiled, 0, 0, 0], name+" down submissions")
    cuts = [v.split()[1:] for v in lines if v.startswith("G01_CUT ")]
    require(len(cuts) == 1 and len(cuts[0]) == 15 and
            all(re.fullmatch("[a-f0-9]{64}", s) for s in cuts[0][:5]), name+" sample")
    weights = [float.fromhex(s) for s in cuts[0][5:]]
    require(all(math.isfinite(v) for v in weights) and any(weights), name+" weights")
    return dict(cut=cuts[0][:5], weights=weights, layers=len(paths), ordered=sum(p[4] for p in paths))


def compare(results, records, witnesses):
    base = results["base"]
    for key, result in results.items():
        require(result["cut"][:3] == base["cut"][:3] and result["weights"] == base["weights"],
                key+" different chunk inputs")
        require(all(records[key][k] == records["base"][k] for k in ("input", "ids", "hashes")),
                key+" different routed slices")
        require(result["scores"][:28] == base["scores"][:28], key+" early activation")
        if key in ("base", "wide"):
            require(signature(result["scores"]) == witnesses[key], key+" changed endpoint")
    for a, b in (("base", "down"), ("wide", "gate")):
        require(results[a]["cut"][3] == results[b]["cut"][3] and
                results[a]["ordered"] == results[b]["ordered"] and
                all(records[a][k] == records[b][k] for k in records[a] if k != "down"),
                a+" middle drift")
        require(results[a]["cut"][4] != results[b]["cut"][4] and
                records[a]["down"] != records[b]["down"], b+" missing down effect")


def review(root, expected):
    require(digest(root/"plan.json") == expected, "plan hash")
    plan = read(root/"plan.json")
    dest = Path(plan["predecessor_release"]).parent.parent / plan["label"]
    require(plan["work"] == jobs(dest, plan["model_assets"]["qwen_q4"]["path"]), "commands")
    require(digest(root/"bench") == plan["assets"]["bench"]["sha256"] and
            digest(root/"tokens.json") == INPUT == plan["tokens_sha256"], "inputs")
    tokens = read(root/"tokens.json")
    require(len(tokens) == 20480, "corpus size")
    results, records = {}, {}
    for step in plan["work"]:
        name = step["name"]
        cmd, code = (read(root/f"{name}-{s}.json") for s in ("command", "exit"))
        env = dict(PATH="/usr/bin:/bin", LANG="C", LC_ALL="C", LD_LIBRARY_PATH="/opt/rocm/lib",
                   TMPDIR=str(dest), **step["env"])
        require(cmd == dict(argv=step["argv"], env=env) and code["actual_exit_code"] == 0 and
                not code["error"] and code["peak_cpu_mc"] <= 100000, name+" exit")
        if name in SAMPLES:
            lines = (root/(name+".stderr")).read_text().splitlines()
            result = inspect(list(map(json.loads, (root/(name+".jsonl")).read_bytes().splitlines())),
                             lines, tokens, "base-a" if name == "base" else "wide")
            result.update(check_path(name, lines, result))
            results[name] = result
            records[name] = unpack((root/SAMPLES[name]).read_bytes(), name in ("gate", "wide"))
    compare(results, records, plan["qualification"]["endpoints"])
    return results


if __name__ == "__main__":
    print(json.dumps(review(Path(sys.argv[1]), sys.argv[2]), sort_keys=True))
