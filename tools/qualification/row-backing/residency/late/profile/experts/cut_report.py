#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline replay of a private, already released Q4 expert comparison."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tarfile

from capture import ORDER, review_cuts
from compare_frontiers import check_receipts
from frontiers import INPUT, SOURCE, digest, read, require
from inject import instrument
from projection import HEADER, evaluate
import workspace as ws

PLAN = "d22f0fa7580f403ab72e015655ed774d02b39d7e997df01d6b9bbfeed64e5476"
RELEASE = "9ce18a21f1bd18474e6c53f196e669bda21ad8c67f24b04357ca8da824ae9b7f"
PARENT = "g01-q4-profile-routing-20261217-r1"


def image(binary):
    lines = subprocess.check_output(["llvm-readelf", "-SW", str(binary)], text=True).splitlines()
    section, = (line for line in lines if ".hip_fatbin " in line)
    offset, size = (int(value, 16) for value in section.split("PROGBITS")[1].split()[1:3])
    with binary.open("rb") as f:
        f.seek(offset)
        payload = f.read(size)
    require(size == len(payload) > 0, "HIP section")
    return size, hashlib.sha256(payload).hexdigest()


def build(stage, parent, plan):
    proof = read(stage / "proof.json")
    require(digest(stage / "proof.json") == plan["build_receipt_sha256"] and
            digest(parent / "proof.json") == proof["parent"], "build receipts")
    for item in plan["immutable"]:
        require(digest(parent / "remote" / Path(item["path"]).name) == item["sha256"], "parent files")
    for name in ("inject.py", "observe.hpp", "executor.cpp", "executor.o"):
        location = Path(__file__).parent if name in ("inject.py", "observe.hpp") else stage
        require(digest(location / name) == proof["cuts"][name], name)
    require(instrument((parent / "executor.cpp").read_bytes()) == (stage / "executor.cpp").read_bytes(),
            "private host injection")
    require(digest(stage / "current.nodebug") == digest(stage / "parent.nodebug") ==
            "4070fdab03ddfe00cbfb4b08e5bfb6aeeba33915401d4f371fb2b069a888a346", "parent object")
    require(proof["binary_sha256"] == digest(stage / "bench") == digest(stage / "remote/bench") and
            image(stage / "bench") == image(parent / "remote/bench") == (proof["bytes"], proof["hip"]),
            "device code")
    return dict(base=proof["base"], binary=proof["binary_sha256"], hip=proof["hip"],
                hip_bytes=proof["bytes"], build_receipt=plan["build_receipt_sha256"])


def storage(stage, plan):
    require(plan["retention"]["export"] == list(ws.EXPORT), "export scope")
    return verified_storage(stage, ws, set(ws.EXPORT))


def verified_storage(stage, policy, exported):
    """Reconcile the archived bytes and the retained subset after release."""
    root = stage / "remote"
    files = {f.name: f for f in root.iterdir()}
    require(all(p.is_file() and not p.is_symlink() for p in files.values()), "files")
    with tarfile.open(stage / "verified-artifacts.tar.gz") as archive:
        require(sorted(archive.getnames()) == sorted(files), "archive entries")
        for entry in archive.getmembers():
            require(entry.isfile(), "archive type")
            with archive.extractfile(entry) as src:
                require(hashlib.file_digest(src, "sha256").hexdigest() == digest(files[entry.name]),
                        "archive " + entry.name)
    sizes = {name: path.stat().st_size for name, path in files.items()}
    active, kept = policy.export_sizes(sizes)
    before = read(root / "admission.json")["storage"]
    require(exported <= files.keys() and before["campaign_bytes"] == policy.INVENTORY and
            before["remaining_bytes"] == policy.RETAINED and before["working_set_bytes"] == policy.ACTIVE and
            before["available_bytes"] >= (300 << 30) + policy.ACTIVE, "temporary budget")
    preview = read(stage / "preview.log")
    ids = preview["identities"]
    require(preview["retained"] == active and preview["count"] == policy.INVENTORY + active and
            {name: data[2] for name, data in ids.items()} == sizes, "working copy")
    expected = {name: data for name, data in ids.items() if name not in exported}
    for action in ("settle", "verify-remote"):
        record = read(stage / (action + ".log"))
        require(record["identities"] == expected and record["retained"] == kept and
                record["count"] == policy.INVENTORY + kept, "settled files")
    final = read(stage / "settled.log")
    require(final["bytes_used"] == policy.INVENTORY + kept and
            final["headroom"] == policy.G01_LIMIT_BYTES - final["bytes_used"] and
            final["registry"] == read(stage / "post-release.log")["registry_sha256"], "final inventory")
    return dict(working_bytes=active, retained_bytes=kept, headroom_bytes=final["headroom"],
                archive_sha256=digest(stage / "verified-artifacts.tar.gz"), registry=final["registry"])


def walk_boundaries(parent, model, validation):
    """Audit the original fixed-length walks, separately from the captured three scores."""
    with model.open("rb") as f:
        raw = f.read(12 << 20)
    require(hashlib.sha256(raw).hexdigest() == HEADER, "token list header")
    key = b"tokenizer.ggml.tokens"
    field = struct.pack("<Q", len(key)) + key + struct.pack("<IIQ", 9, 8, 248320)
    start = offset = raw.index(field) + len(field)
    pieces = {}
    for token in range(248320):
        size, = struct.unpack_from("<Q", raw, offset)
        if token in (11, 198, 378, 1789, 248046):
            pieces[token] = raw[offset+8:offset+8+size].decode()
        offset += 8 + size
    expected = read(validation / "g01-halo-qwen-c8-template-2026-12-13.json")["tokenizer_sha256"]["tokens"]
    require(hashlib.sha256(raw[start:offset]).hexdigest() == expected and
            pieces == {11: ",", 198: "Ċ", 378: "Ġe", 1789: "Ġdi", 248046: "<|im_end|>"}, "vocabulary")
    root = parent / "remote"
    tokens = read(root / "tokens.json")
    hashes = read(root / "strong-closure.json")["artifact_hashes"]
    data = {}
    for arm in ("base", "trial"):
        for mode in ("ar", "mtp"):
            for order in ("a", "b"):
                name = f"timing-q4-{mode}-{arm}-{order}.jsonl"
                require(digest(root / name) == hashes[name], name)
                rows = list(map(json.loads, (root / name).read_bytes().splitlines()))
                identity, = (r for r in rows if r["event"] == "identity")
                jobs = [r for r in rows if r["event"] == "job"]
                require(identity["eos_policy"] == "ignore" and len(jobs) == 10, "walk protocol")
                for i, job in enumerate(jobs, 1):
                    ids = job["output_ids"]
                    require(job["prompt_tokens"] == i * 2048 and len(ids) == 128 and
                            data.setdefault((arm, i), ids) == ids, "different order or mode")
    rows = []
    for i in range(5, 11):
        row = dict(depth=i * 2048, next_corpus_id=tokens[i * 2048] if i * 2048 < len(tokens) else None)
        for arm in ("base", "trial"):
            ids = data[arm, i]
            row[arm] = dict(first_three=ids[:3], first_im_end=ids.index(248046) if 248046 in ids else None)
        rows.append(row)
    return dict(vocabulary_sha256=expected, eos_policy="ignore", late_blocks=rows)


def report(evidence, model, validation):
    stage, parent = evidence / ws.LABEL, evidence / PARENT
    root = stage / "remote"
    receipt = check_receipts(stage, PLAN, ORDER)
    require(receipt["release"] == RELEASE, "release")
    for action in ("relink3", "copies", "recopy", "preview", "settle", "verify-remote", "settled"):
        require((stage / (action + ".exit")).read_text().strip() == "0", action)
    plan = read(stage / "plan.json")
    proof = build(stage, parent, plan)
    inventory = storage(stage, plan)
    cuts = review_cuts(root, parent / "remote", PLAN)
    require(json.loads(json.dumps(cuts)) == read(root / "review.stdout"), "review replay")
    prior = read(validation / "g01-halo-q4-10k-scores-2026-12-17.json")
    require(prior["source_plan"] == SOURCE and prior["input_sha256"] == INPUT, "reference")
    for key, row in cuts.items():
        anchor = prior["runs"][key]
        require(row["scores"] == anchor["logits_sha256"] and row["ids"] == anchor["ids"],
                "changed logits")
    scores = evaluate(root, model)
    per_expert = [dict(expert=row["expert"], **{key: row["metrics"][key]["relative_l2"]
                  for key in ("middle_base", "middle_wide", "down_base", "down_wide")})
                  for row in scores["per_expert"]]
    return dict(schema="g01.q4.experts.v1", label=ws.LABEL, timing=False, promoted=False,
                layer=0, prompt_row=10239, mode="AR", input_sha256=INPUT, runs=cuts,
                release=receipt, storage=inventory, build=proof, prefix_12mib_sha256=scores["header"],
                walk=walk_boundaries(parent, model, validation),
                matched_slices=30, scalar_dot_checks=90, aggregate=scores["aggregate"],
                per_expert_relative_l2=per_expert)


if __name__ == "__main__":
    print(json.dumps(report(*map(Path, sys.argv[1:])), indent=2, sort_keys=True))
