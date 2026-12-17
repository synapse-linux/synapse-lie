# SPDX-License-Identifier: MIT
"""Paired teacher-forced choices and a local F64 oracle for one identical routed row."""
import json
from pathlib import Path
import sys

import numpy as np

from cross_review import SAMPLES, digest, read, require, review, unpack
from matched_result import PLAN as ENDPOINTS, paired
from cut_report import image
from factor import generate
from cross_review import signature
import projection as reference


def verified(stage):
    root = stage/"remote"
    plan = read(stage/"plan.json")
    key = digest(stage/"plan.json")
    strong, release = (read(root/n) for n in ("strong-closure.json", "release.json"))
    post = read(stage/"post-release.json")
    require(strong["plan_sha256"] == release["plan_sha256"] == key and
            release["strong_closure_sha256"] == digest(root/"strong-closure.json") == post["strong_sha256"]
            and post["release_sha256"] == digest(root/"release.json") and post["passed"]
            and post["scans"] == [dict(owned=[], kfd=[])]*2, "retirement")
    require(strong["failure"] is None and strong["retirement_passed"] and strong["registry_owned"]
            and strong["model_metadata_unchanged"] and all(
                p["actual_exit_code"] == 0 and not p["error"] and p["peak_cpu_mc"] <= plan["cpu_limit_mc"]
                for p in strong["phases"].values()), "phase failure")
    for name, value in strong["artifact_hashes"].items():
        require(Path(name).name == name and digest(root/name) == value, "inventory "+name)
    results = review(root, key)
    require(results == read(root/"review.stdout"), "review replay")
    return results


def choices(results):
    margins, arms = {}, {}
    for key, result in results.items():
        scores = result["scores"]
        block = [s for s in scores if s[0] == 14336]
        require([v[2] for v in block[:6]] == [11, 198]*3 and block[-1][:3] == [14336, 6, 11],
                "14K history")
        margins[key] = block[-1][7] - block[-1][9]
        arms[key] = dict(best=block[-1][3], margin=margins[key], ordered=result["ordered"],
                         late=paired(results["base"]["scores"][28:], scores[28:]))
    return dict(arms=arms, interaction=margins["wide"]-margins["gate"]-margins["down"]+margins["base"])


def arithmetic(root, model_path, weights):
    samples = {key: unpack((root/name).read_bytes(), key in ("gate", "wide"))
               for key, name in SAMPLES.items()}
    base = samples["base"]
    rows = []
    with model_path.open("rb") as model:
        offsets = reference.offsets(model)
        for slot, expert in enumerate(base["ids"]):
            pieces = {part: reference.weight(model, offsets[part], part, expert, base["hashes"][3*slot+i])
                      for i, part in enumerate(reference.SHAPES)}
            exact, differences = reference.compare_row(base, samples["wide"], slot, pieces)
            for key, oracle in (("gate", "down_wide_as_q8"), ("down", "down_base_as_half")):
                device = np.asarray(samples[key]["down"][slot*2560:(slot+1)*2560])
                delta = device - exact["down"]
                differences["down_"+key] = delta
                differences["down_"+key+"_residual"] = delta - differences[oracle]
            rows.append((exact, differences))
    # This weighted vector excludes shared experts, normalization and HC.
    # No assumption about the provider's final reduction order is required.
    def combine(index):
        return {key: np.asarray(weights) @ np.stack([r[index][key] for r in rows])
                for key in rows[0][index] if key.startswith("down")}
    return dict(experts=base["ids"], weights=weights, aggregate=reference.measure(rows),
                weighted=reference.measure([(combine(0), combine(1))]))


PLAN = "6c7d842318b601a221d5d6594e45c09023be64dc72eec19118dd48c0ea8cf41c"


def report(stage, weights, host):
    parent = stage.with_name("g01-q4-components-14k-20261217-r2")
    plan = read(stage/"plan.json")
    proof = read(stage/"proof.json")
    require(digest(stage/"plan.json") == PLAN and
            digest(parent/"plan.json") == plan["reference_plan_sha256"] == ENDPOINTS and
            digest(stage/"proof.json") == plan["build_receipt_sha256"] and
            digest(parent/"proof.json") == proof["parent"], "source plans")
    for name, value in proof["sha256"].items():
        require(digest(stage/name) == value, name)
    require(proof["hip"] == list(image(parent/"bench")) == list(image(stage/"bench")) and
            proof["identity"] == read(parent/"proof.json")["identity"] and
            proof["sha256"]["bench"] == plan["assets"]["bench"]["sha256"], "binary identity")
    header, observed = generate(host.read_bytes())
    require(header == (stage/"observe.hpp").read_text() and observed == (stage/"executor.cpp").read_text(),
            "host generator changed")
    for arm, name in (("base", "base-a"), ("wide", "wide")):
        lines = (parent/"remote"/(name+".stderr")).read_text().splitlines()
        values = [json.loads(v.split(" ", 1)[1]) for v in lines if v.startswith("G01_MATCH ")]
        require(len(values) == 63 and signature(values) == plan["qualification"]["endpoints"][arm],
                arm+" endpoint")
    data = verified(stage)
    local = arithmetic(stage/"remote", weights, data["base"]["weights"])
    post = read(stage/"post-release.json")
    strong = read(stage/"remote"/"strong-closure.json")
    return dict(schema="g01.q4.projection.v1", promoted=False, label=plan["label"],
                receipt=dict(plan=PLAN, parent=ENDPOINTS, release=post["release_sha256"],
                             strong=post["strong_sha256"], inventory=len(strong["artifact_hashes"]),
                             binary=proof["sha256"]["bench"], build=proof["source"], hip=proof["hip"],
                             tokens=plan["tokens_sha256"], endpoints=plan["qualification"]["endpoints"]),
                cuts={name: row["cut"] for name, row in data.items()},
                **choices(data), arithmetic=local)


if __name__ == "__main__":
    print(json.dumps(report(*map(Path, sys.argv[1:])), sort_keys=True, indent=2, allow_nan=False))
