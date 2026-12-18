#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare the unforced Q2 builds and independently check the Q4 fallback."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import c1_bitmap as bitmap
import c1_bitmap_q2 as forced
from c1_attention import release
from report import check, read, sha
from seed_peers.images import extract, sections

RUN = "g01-q2-sparse-dpp-auto-walk8k-20261216-r1"
PLAN = "c26fd68de0c8588e89b26fc79f744257f7f50a92495752bfae626f84e32aeac2"
BUILD = "g01-q2-sparse-dpp-auto-build-20261216-r1"
SOURCE = "41dc051f6c2cba2d72f0b1dd498d84cd6f5d67fd"
base = bitmap.base


def protocol(plan, parent, other):
    """Reconstruct every command from the two fixed-switch windows."""
    check(plan["label"] == RUN and plan["source_plan"] == forced.PLAN and plan["q4_control"] == bitmap.PLAN
          and plan["orders"] == base.ORDERS and plan["qualification"] == base.GATE
          and not plan["rehearsal"] and not plan["future_grant"], "wrong automatic scope")
    for field in ("tokens_sha256", "model_assets", "reference_plan_sha256", "cpu_limit_mc",
                  "minimum_available_memory_bytes", "time_limit_s", "lease_policy", "leases"):
        check(plan[field] == parent[field] == other[field], "unexpected "+field)
    check(plan["archived_outputs"] == parent["archived_outputs"] and plan["expected_counts"] ==
          parent["expected_counts"] and plan["q4_outputs"] == other["archived_outputs"], "different outputs")
    work = []
    for key in ("bench", "prior"):
        work.append(dict(parent["work"][0], name="preflight-"+key,
                         argv=[plan["assets"][key]["path"], "--build-info"]))
    for label, src in ((forced.RUN, parent["work"][1:]), (bitmap.RUN, other["work"][-4:])):
        for step in src:
            _, model, mode, arm, *_ = step["name"].split("-")
            if model == "q4" and arm == "control":
                continue
            item = json.loads(json.dumps(step).replace(label, RUN))
            check(item["env"].pop(bitmap.SWITCH) == ("1" if arm == "current" else "0"), "unexpected parent")
            if arm == "control":
                args = item["argv"]
                args[args.index("--suite")-1] = plan["assets"]["prior"]["path"]
            work.append(item)
    check(plan["work"] == work and len(work) == 24, "automatic order, arguments or environment")


def audit_images(remote, expected):
    """Compare executable code and read-only sections across all production GPU objects."""
    with tempfile.TemporaryDirectory() as tmp:
        binaries = [extract(remote/arm, Path(tmp)/arm) for arm in ("prior", "bench")]
        hashes = []
        for left, right in zip(*binaries, strict=True):
            original = sections(left)
            check(original == sections(right), "GPU .text or .rodata changed "+left.name)
            hashes.append(sha256(original[".text"][1]).hexdigest())
        check(len(hashes) == 47 and hashes == expected, "unexpected HIP inventory")
    return hashes


def verify_build(evidence, plan):
    proof = evidence/BUILD/"proof.json"
    values = read(proof)
    root = evidence/RUN
    remote = root/"remote"
    check(sha(proof) == plan["isa_receipt_sha256"] and values["build"] == SOURCE and
          values["modified"] == ["src/models/qwen38_flash_next/kernels/rocm/executor.cpp"],
          "wrong provider patch")
    assets = plan["assets"]
    check(assets["prior"]["sha256"] == values["prior"] == sha(evidence/forced.RUN/"remote"/"bench")
          and assets["bench"]["sha256"] == values["binaries"]["bench"]["sha256"], "binary drift")
    check(assets["bench"]["identity"] == dict(assets["prior"]["identity"], build_id=SOURCE),
          "changed measurement identity")
    for key in assets:
        check(read(remote/f"preflight-{key}.stdout") == assets[key]["identity"], "masked identity")
    audit_images(remote, values["audit"]["text_sha256"])
    return values


def compare_profiles(series, reference):
    for a, b in zip(series, reference, strict=True):
        check(a["normalized"] == b["normalized"] and a["launches"] == b["launches"],
              "unexpected launches against explicit selection")


def report(evidence):
    explicit = forced.report(evidence)
    check(explicit["timing_pass"], "explicit activation did not pass")
    root = evidence/RUN
    remote = root/"remote"
    plan, sealed, window = release(root, PLAN, explicit["window"])
    other = read(evidence/bitmap.RUN/"plan.json")
    protocol(plan, read(evidence/forced.RUN/"plan.json"), other)
    bitmap.verify_review(root, plan, sealed, traces=6)
    builds = verify_build(evidence, plan)
    tokens = read(remote/"tokens.json")
    prior = plan["assets"]["prior"]["identity"]["build_id"]
    fallback, modes = {}, {}
    archive = evidence/bitmap.RUN/"remote"
    controls = read(archive/"review.stdout")["traces"]
    for mode in base.ORDERS:
        modes[mode] = bitmap.compare(remote, plan, tokens, sealed, mode, "q2", control_build=prior)
        for arm in base.ARMS:
            compare_profiles(modes[mode]["profiles"][arm], explicit["modes"][mode]["profiles"][arm])
        key, original = [f"trace-q4-{mode}-{arm}" for arm in ("current", "control")]
        fallback[mode] = bitmap.profile(remote, key, mode, "control", other, sealed["traces"][key], "q4")
        expected = bitmap.profile(archive, original, mode, "control", other, controls[original], "q4")
        compare_profiles(fallback[mode], expected)
    verdict = all(row["timing_pass"] for row in modes.values())
    check(verdict == sealed["timings_ok"], "aggregate verdict mismatch")
    peak = max(row["peak_cpu_mc"] for row in read(remote/"strong-closure.json")["phases"].values())
    check(peak <= plan["cpu_limit_mc"], "temperature")
    return dict(window=window, build=builds, gate=base.GATE, peak_cpu_mc=peak, timing_pass=verdict,
                tokens_sha256=plan["tokens_sha256"], output_ids_checked=len(sealed["runs"])*4*128,
                modes=modes, q4_fallback=fallback)


if __name__ == "__main__":
    bitmap.render(__doc__, report, "Automatic Q2 bitmap")
