# SPDX-License-Identifier: MIT
"""Replay automatic Q4 prompt dispatch and compare the earlier uninstrumented outputs."""
import json
from pathlib import Path
import sys

import c8_q4_auto as auto
import c8_q4_exclusive_result as prior
import c8_q4_prompt_result as native
from c8_q4_prompt import digest, read, require

PLAN = "7e70596d2b5bf59ccff8e720f0d02392a0e4d0d9a101f4fb60e2d5f5cf4d7073"


def report(evidence):
    module = auto.reviewer()
    stage = evidence/module.LABEL
    previous = auto.parent.LABEL
    plan = read(stage/"plan.json")
    data = native.window(evidence, module, PLAN, previous, auto.source().encode(),
                         phase_scores=False)
    reference = prior.report(evidence)
    original = read(evidence/previous/"remote/plan.json")
    require(all(plan[key] == original[key] for key in ("boot_id", "model_assets", "storage"))
            and data["inputs"] == reference["inputs"], "changed model or backing")
    root = Path(__file__).parent
    require(digest(root/"seed_peers/c8-auto.c") == data["binaries"]["probe"], "observer source")
    for step in plan["work"][1:]:
        name = step["name"]
        mode, variant, _ = name.split("-")
        base = mode+"-off-a"
        env, = [dict(s["env"]) for s in original["work"] if s["name"] == base]
        if variant == "auto":
            del env[module.SWITCH]
        require(step["env"] == env, name+" changed environment")
        row, control = data["runs"][name], reference["runs"][base]
        require(row["outputs"] == control["outputs"] and row["counts"] == control["counts"],
                name+" changed historical outputs or verifier counts")
        require((row["batches"], row["singles"]) == (control["batches"], control["singles"]),
                name+" changed decode batches")
        path = stage/"remote"/(name+".jsonl")
        require(digest(path) == row["raw"], "raw events changed")
        events = map(json.loads, path.read_bytes().splitlines())
        row["latency"] = prior.latency([j for j in events if j["event"] == "job"])
    return dict(data, schema="synapse-lie.q4-c8-auto.v1", control=prior.PLAN,
                scope="Host dispatch and exact output checks only. Instrumented clocks.",
                matches=sum(len(row["outputs"]) for row in data["runs"].values()))


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, sort_keys=True))
