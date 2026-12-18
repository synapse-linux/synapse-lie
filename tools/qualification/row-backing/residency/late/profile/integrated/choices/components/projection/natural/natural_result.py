# SPDX-License-Identifier: MIT
"""Check the frozen inputs and compare task outcomes independently of token equality."""
import json
from pathlib import Path
import sys

from c1_task_score import grade
from cut_report import image
from matched_review import digest, read, require
from natural_review import audit
from release_checks import verified
from requests_14k import render_inputs

PLAN = "dac948881e0b9d18d230294e12b5c7ce5771dbb1caa560402e9f598395f53fd3"
PREVIOUS = "6c7d842318b601a221d5d6594e45c09023be64dc72eec19118dd48c0ea8cf41c"


def assess(task, ids, finish, vocab):
    # The two expected answers are ASCII. Reject unexpected bytes and
    # special markers rather than normalizing extra text into a pass.
    text = "".join(vocab[t] for t in ids).replace("Ġ", " ").replace("Ċ", "\n")
    valid = text.isascii() and grade(task, dict(role="assistant", content=text), finish)
    return dict(passed=valid, text=text, ids=ids, finish=finish)


def report(stage, validation):
    prev = stage.with_name("g01-q4-projection-20261217-r1")
    parent = stage.with_name("g01-q4-components-14k-20261217-r2")
    plan = read(stage/"plan.json")
    proof = read(stage/"proof.json")
    require(digest(stage/"plan.json") == PLAN and
            digest(prev/"plan.json") == plan["reference_plan_sha256"] == PREVIOUS and
            digest(prev/"remote"/"release.json") == plan["predecessor_release_sha256"] and
            digest(prev/"remote"/"strong-closure.json") == plan["predecessor_strong_sha256"] and
            digest(stage/"proof.json") == plan["build_receipt_sha256"] and
            digest(parent/"proof.json") == proof["parent"], "source plans")
    for name, value in proof["sha256"].items():
        require(digest((parent if name == "route.o" else stage)/name) == value, name)
    require(proof["hip"] == list(image(parent/"bench")) == list(image(stage/"bench")) and
            proof["identity"] == read(parent/"proof.json")["identity"] and
            proof["sha256"]["bench"] == plan["assets"]["bench"]["sha256"], "binary identity")
    link = read(stage/"link.json")
    require("-Wl,--wrap=lie_sequence_prefill" in link and "-Wl,--wrap=lie_sequence_decode" not in link
            and not any(s.endswith("matched.o") for s in link), "decode wrapper")
    spec = plan["qualification"]
    require(digest(Path(grade.__code__.co_filename)) == spec["grader"] and
            digest(Path(render_inputs.__code__.co_filename)) == spec["renderer"], "grader or renderer")
    data = verified(stage, audit)
    prompts, tokenizer, vocab = render_inputs(stage.parent, validation)
    require(tokenizer == spec["tokenizer"], "tokenizer")
    answers = {}
    for task, (chat, pin) in prompts.items():
        require(read(stage/"remote"/(task+".json")) == chat and pin == spec["prefixes"][task],
                "request changed")
        pair = {}
        for arm in ("base", "wide"):
            sample = data[task+"-"+arm]
            pair[arm] = assess(task, sample["ids"], sample["finish"], vocab)
            pair[arm]["late_down"] = [s[9] for s in sample["route"][4:]]
        pair["identical_tokens"] = pair["base"]["ids"] == pair["wide"]["ids"]
        answers[task] = pair
    post = read(stage/"post-release.json")
    strong = read(stage/"remote"/"strong-closure.json")
    return dict(schema="g01.q4.natural.v1", promoted=False, label=plan["label"],
                receipt=dict(plan=PLAN, parent=PREVIOUS, release=post["release_sha256"],
                             strong=post["strong_sha256"], inventory=len(strong["artifact_hashes"]),
                             binary=proof["sha256"]["bench"], build=proof["source"], hip=proof["hip"]),
                answers=answers, qualification=spec, tokens=14336, max_new=64)


if __name__ == "__main__":
    print(json.dumps(report(*map(Path, sys.argv[1:])), sort_keys=True, indent=2))
