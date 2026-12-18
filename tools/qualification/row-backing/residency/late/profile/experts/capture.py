#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Fixed-size observer record, checked separately from the benchmark."""
import json
import math
from pathlib import Path
import re
import struct
import sys

from frontiers import SOURCE, digest, inspect, phase, read, require

ORDER = ("base-a", "trial-a")


def commands(source, output):
    jobs = [dict(source["work"][0])] + [phase(source, output, k) for k in ORDER]
    for step in jobs:
        step["argv"] = [str(output / "bench"), *step["argv"][1:]]
        if step["name"] in ORDER:
            step["env"]["G01_EXPERT_SAMPLE"] = step["name"].split("-")[0] + ".bin"
    return jobs


def unpack(raw, wide):
    result = {}
    offset = 0
    for name, fmt in (("ids", "10i"), ("hashes", "65s" * 30),
                      ("input", "2560f"), ("narrowed", "2560e"), ("gate", "6400f"),
                      ("up", "6400f"), ("middle", "6400f"), ("half_middle", "6400e"),
                      ("down", "25600f")):
        result[name] = struct.unpack_from("<" + fmt, raw, offset)
        offset += struct.calcsize("<" + fmt)
    require(offset == len(raw), "record length")
    ids = result["ids"]
    require(len(set(ids)) == 10 and all(0 <= i < 512 for i in ids), "expert IDs")
    require(all(re.fullmatch(b"[0-9a-f]{64}\x00", h) for h in result["hashes"]), "expert hashes")
    result["hashes"] = [h[:-1].decode() for h in result["hashes"]]
    unused = {"gate", "up", "middle"} if wide else {"half_middle", "narrowed"}
    for field in result.keys() - {"ids", "hashes"}:
        row = result[field]
        require(all(math.isfinite(x) for x in row) and bool(any(row)) == (field not in unused),
                field + " capture")
    return result


def review_cuts(root, parent, expected):
    require(digest(root / "plan.json") == expected and digest(parent / "plan.json") == SOURCE, "plans")
    plan, source = read(root / "plan.json"), read(parent / "plan.json")
    target = Path(plan["predecessor_release"]).parent.parent / plan["label"]
    require(plan["work"] == commands(source, target), "commands")
    require(digest(root / "bench") == plan["assets"]["bench"]["sha256"] and
            digest(parent / "tokens.json") == source["tokens_sha256"], "binary or input")
    report, cuts = {}, []
    for job in plan["work"]:
        name = job["name"]
        cmd, code = (read(root / f"{name}-{suffix}.json") for suffix in ("command", "exit"))
        require(cmd["argv"] == job["argv"] and job["env"].items() <= cmd["env"].items() and
                code["actual_exit_code"] == 0 and not code["error"] and code["peak_cpu_mc"] <= 100000,
                name + " execution")
        if name not in ORDER:
            continue
        rows = [json.loads(s) for s in (root / f"{name}.jsonl").read_bytes().splitlines()]
        run = inspect(rows, (root / f"{name}.stderr").read_text().splitlines(), read(parent / "tokens.json"),
                      source["assets"]["bench"]["identity"]["build_id"], name)
        hashes = [r["full_logits_sha256"] for r in run["scores"]]
        require(hashes == plan["qualification"]["logits"][name], name + " changed original scores")
        path = root / job["env"]["G01_EXPERT_SAMPLE"]
        cut = unpack(path.read_bytes(), name == "trial-a")
        cuts.append(cut)
        report[name] = dict(ids=run["ids"], scores=hashes, sample=digest(path),
                            experts=cut["ids"], final_dispatch=run["profile"][-1])
    require(all(cuts[0][field] == cuts[1][field] for field in ("ids", "input", "hashes")),
            "routes, inputs or expert weights differ")
    return report


if __name__ == "__main__":
    root = Path(sys.argv[1])
    print(json.dumps(review_cuts(root, root.parent / "g01-q4-profile-routing-20261217-r1", sys.argv[2]),
                     sort_keys=True))
