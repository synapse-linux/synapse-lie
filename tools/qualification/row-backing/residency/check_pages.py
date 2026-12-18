#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check one sealed HIP context growth probe without any model or GPU calls."""
import hashlib
import json
from pathlib import Path
import sys


def require(value, reason):
    if not value:
        raise ValueError(reason)


def result(row):
    fields = {"device", "runtime", "driver", "supported", "granularity",
              "reserved", "mapped", "launches", "copy_bytes"}
    require(row.keys() == fields and all(type(v) is int for v in row.values()),
            "unexpected observation")
    require(row["device"] == 0 and min(row["runtime"], row["driver"]) > 0,
            "unidentified runtime")
    grain = row["granularity"]
    counts = tuple(row[k] for k in ("reserved", "mapped", "launches", "copy_bytes"))
    if row["supported"] == 0:
        require(grain == 0 and counts == (0, 0, 0, 0), "unsupported with activity")
        return "unsupported"
    require(row["supported"] == 1 and 64 <= grain <= 16 << 20, "bad granularity")
    capacity = ((524288 * 512 + grain - 1) // grain) * grain
    require(counts == (capacity, 2 * grain, 2, 64), "incomplete graph or boundary check")
    return "exact"


def review(root, digest):
    def read(name):
        return json.loads((root / name).read_bytes())

    def sha(name):
        return hashlib.sha256((root / name).read_bytes()).hexdigest()

    plan = read("plan.json")
    require(sha("plan.json") == digest == read("admission.json")["plan_sha256"]
            and sha("review.py") == plan["review_sha256"]
            and sha("bench") == plan["assets"]["bench"]["sha256"], "wrong input")
    identity = {"probe": "qwen-context-pages", "version": 1}
    require(plan["assets"]["bench"]["identity"] == read("preflight-bench.stdout") == identity
            and plan["schema"] == "synapse-lie.qwen-context-pages.v1"
            and not plan["model_assets"] and not plan["storage"], "wrong scope")
    runs = []
    require(len(plan["work"]) == 2, "wrong command count")
    for step, name, flag in zip(plan["work"], ("preflight-bench", "growth"),
                                ("--build-info", "--probe")):
        actual = read(name + "-command.json")
        masks = {k + "_VISIBLE_DEVICES": "-1" for k in ("HIP", "ROCR", "CUDA")}
        extra = masks if name == "preflight-bench" else {}
        env = dict(PATH="/usr/bin:/bin", LANG="C", LC_ALL="C", LD_LIBRARY_PATH="/opt/rocm/lib")
        require(step["name"] == name and actual["argv"] == step["argv"]
                == [plan["assets"]["bench"]["path"], flag] and step["env"] == extra
                and actual["env"] == env | extra, "wrong invocation")
        status = read(name + "-exit.json")
        require(status["actual_exit_code"] == 0 and status["error"] is None
                and 0 < status["peak_cpu_mc"] <= plan["cpu_limit_mc"]
                and status["seconds"] <= step["timeout_s"], "failed or unbounded")
        runs.append(name)
    require(read("growth-kfd-retirement.json")[-1] == [], "KFD still occupied")
    data = read("growth.stdout")
    verdict = result(data)
    return dict(plan_sha256=digest, runs=runs, observation=data, verdict=verdict,
                exact=verdict == "exact", inference=False)


if __name__ == "__main__":
    print(json.dumps(review(Path(sys.argv[1]), sys.argv[2]), sort_keys=True, indent=2))
