#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile native Q4 dispatch, timings, visible responses and release."""
import base64
import hashlib
import json
from pathlib import Path
import signal
import sys
import tarfile

from jinja2.sandbox import ImmutableSandboxedEnvironment

from c1_task_score import grade
from compare_frontiers import check_receipts
from comparison import compare
from cut_report import image, verified_storage
from frontiers import read, digest, require
from gdn_template import encode, load_metadata
import integrated_review as review
import native_stage as storage
import tasks

FAILED = "6e8e29930336b49dd604378f8cfb06184fcbb1b3337d481fc0e0b21ab5ed11f2"
PLAN = "f5036f7cf1bb59af9e4835307218583557c0fde6f299565e467a048700254ed9"
HERE = Path(__file__).resolve().parent


def failure(previous, plan):
    """Match the interrupted COMGR output to the original device object."""
    root = previous / "remote"
    strong, release = read(root/"strong-closure.json"), read(root/"release.json")
    external = read(previous/"post-release.log")
    require(digest(root/"plan.json") == release["plan_sha256"] == strong["plan_sha256"] == FAILED
            and digest(root/"release.json") == external["release_sha256"] == plan["predecessor_release_sha256"]
            and digest(root/"strong-closure.json") == external["strong_sha256"] ==
            plan["predecessor_strong_sha256"] == release["strong_closure_sha256"]
            and external["scans"] == [{"kfd": [], "owned": []}]*2 and external["passed"]
            and strong["retirement_passed"] and strong["registry_owned"] and strong["model_metadata_unchanged"]
            and strong["failure"] == "Phase failed: probe-ar-base", "failed observer custody")
    files = strong["artifact_hashes"]
    require(all(digest(root/k) == v for k, v in files.items()), "failed observer hashes")
    with tarfile.open(previous/"verified-artifacts.tar.gz") as bundle:
        require(sorted(bundle.getnames()) == sorted(p.name for p in root.iterdir()) and
                all(m.isfile() and hashlib.file_digest(bundle.extractfile(m), "sha256").hexdigest()
                    == digest(root/m.name) for m in bundle.getmembers()), "failed observer export")
    codes = {k: v["actual_exit_code"] for k, v in strong["phases"].items()}
    require(codes == {"preflight-bench": 0, "preflight-probe": 0, "probe-ar-base": -signal.SIGXFSZ},
            "unexpected observer failure")
    blobs = {}
    for name, row in read(previous/"scratch.log").items():
        if "data" in row:
            require(name.startswith("comgr-"+str(strong["owned_identities"][-1]["pid"])+"-"), "scratch owner")
            data = base64.b64decode(row["data"], validate=True)
            require(data == (previous/("comgr."+row["sha256"])).read_bytes() and
                    hashlib.sha256(data).hexdigest() == row["sha256"], "COMGR copy")
            blobs[Path(name).parent.name] = data
    packed, partial = blobs["input"], blobs["output"]
    entry, = [v for v in read(previous/"compact.json")["objects"]
              if v["bundle"] == hashlib.sha256(packed).hexdigest()]
    bench = (root/"bench").read_bytes()
    offset = bench.index(partial)
    size = entry["before"] - 4096
    require(len(partial) == 512 << 10 and size > len(partial) and packed in (root/"probe").read_bytes()
            and hashlib.sha256(bench[offset:offset+size]).hexdigest() == entry["image"]
            and read(previous/"settled.log")["bytes_used"] == storage.INVENTORY, "truncated object")
    return dict(plan=FAILED, release=external["release_sha256"], strong=external["strong_sha256"],
                exits=codes, member=entry["name"], expected=size, observed=len(partial),
                input_bytes=len(packed), sealed_files=len(files), retained_bytes=read(previous/"settle.log")["retained"])


def binaries(stage, plan, *, build=review.BUILD, reviewer=None):
    proof = read(stage/"proof.json")
    expected = digest(HERE/"integrated_review.py") if reviewer is None else hashlib.sha256(reviewer).hexdigest()
    require(proof["source"] == build and digest(stage/"proof.json") == plan["build_receipt_sha256"]
            and digest(HERE/"route.c") == plan["qualification"]["route"]
            and expected == plan["review_sha256"], "build identity")
    for name, h in proof["sha256"].items():
        if name != "synapse-lie-bench":  # Original unstripped client identified by its build receipt.
            require(digest((HERE if name == "route.c" else stage)/name) == h, "build input "+name)
    diag = read(stage/"compact.json")
    bench = stage/"remote/bench"
    require(diag["sha256"] == plan["assets"]["probe"]["sha256"] == digest(stage/"probe") and
            diag["original"] == proof["sha256"]["synapse-lie-bench"] and
            digest(bench) == digest(stage/"bench") and
            image(bench) == image(stage/"probe") == tuple(proof["hip"]) and
            len(diag["objects"]) == proof["device_images"] == 47 and
            digest(stage/"compact.json") == plan["isa_receipt_sha256"] and
            b"G01_PREFILL [" not in bench.read_bytes() and b"G01_PREFILL [" in (stage/"probe").read_bytes(),
            "observer and timed executable")
    return dict(source=proof["source"], loaded_sections=proof["loaded_sections"], hip=proof["hip"],
                device_images=proof["device_images"], sha256=proof["sha256"])


def responses(evidence, validation, root, rows, outputs, *, arms=review.CROSS):
    header = evidence / "g01-q2-sparse-dpp-auto-quality-20261216-r1" / "q2-prefix.bin"
    asset = read(evidence / "g01-q2-hc-auto-20261217-r1" / "plan.json")["model_assets"]["qwen_q2"]
    reference = read(validation/"g01-halo-qwen-c8-template-2026-12-13.json")
    template, vocab, merges, identity = load_metadata(header, asset)
    require(identity == reference["tokenizer_sha256"], "tokenizer mismatch")
    render = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True).from_string(template).render
    ids = {token: i for i, token in enumerate(vocab)}
    ranks = {tuple(pair.split(" ")): i for i, pair in enumerate(merges)}
    end = ids["<|im_end|>"]
    checks = {}
    for task in tasks.TASKS:
        messages = tasks.fixture(task)["messages"]
        require(read(root/(task+".json"))["messages"] == messages, "changed task")
        expected = encode(render(messages=messages, add_generation_prompt=True, enable_thinking=False), ids, ranks)
        require(len(expected) == 10240 and tasks.ids_hash(expected) == review.PROMPTS[task], "template")
        for arm in arms:
            name = task+"-"+arm
            actual, = [v["physical_ids"] for v in records(root, name) if v["event"] == "input"]
            out = outputs[name]
            visible = out[:-1] if out and out[-1] == end else out
            text = "".join(vocab[t] for t in visible).replace("Ġ", " ").replace("Ċ", "\n")
            checks[name] = dict(input_exact=actual == expected, output_ids=out, text=text,
                                passed=end not in visible and text.isascii() and
                                grade(task, dict(role="assistant", content=text), rows[name]["finish"]))
    return end, dict(tokenizer_sha256=identity, tasks=checks,
                     passed=sum(x["passed"] for x in checks.values()),
                     exact_inputs=sum(x["input_exact"] for x in checks.values()))


def records(root, name):
    return list(map(json.loads, (root/(name+".jsonl")).read_bytes().splitlines()))


def report(evidence, validation):
    stage = evidence/storage.LABEL
    root = stage/"remote"
    plan = read(stage/"plan.json")
    receipt = check_receipts(stage, PLAN, ("preflight-probe", *review.ORDER))
    receipt["order"] = [s["name"] for s in plan["work"]]
    require(digest(HERE.parents[4]/"qwen-mtp-confidence/c1_task_score.py") == plan["qualification"]["grader"],
            "frozen grader")
    for action in ("copies", "recopy", "retained-copies", "preview", "settle", "verify-remote", "settled"):
        require((stage/(action+".exit")).read_text().strip() == "0", action)
    for name, status in read(root/"strong-closure.json")["phases"].items():
        require(status.items() <= read(root/(name+"-exit.json")).items(), "phase record "+name)
    require(storage.policy() == plan["retention"], "storage contract")
    inventory = verified_storage(stage, storage, {f.name for f in root.iterdir()} - set(storage.KEEP))
    rows = review.review(root, PLAN)
    require(rows == read(root/"review.stdout"), "review replay")
    outputs = {}
    for name in review.ORDER:
        outputs[name], = [v["output_ids"] for v in records(root, name) if v["event"] == "job"]
    end, scores = responses(evidence, validation, root, rows, outputs)
    return dict(schema="g01.q4.integrated.10k.v1", promoted=False, label=storage.LABEL, receipt=receipt,
                observer_failure=failure(evidence/storage.LABEL.replace("-r2", "-r1"), plan),
                storage=inventory, build=binaries(stage, plan), rows=rows, quality=scores,
                comparisons=compare(rows, outputs, end))


if __name__ == "__main__":
    print(json.dumps(report(*map(Path, sys.argv[1:])), indent=2, sort_keys=True))
