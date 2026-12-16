#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile the MTP OFF and ON traces with the unprofiled factorial cohorts."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

from c1_ssm import geometry, name
import c8_dispatch as dispatch
import c8_factorial as control
import c8_pairs
from report import check, read, sha

PLAN = "2fff758c89e61c3d622d581bc98b4f5f17933bdd8c398796d110489c5ae861db"
RUN = "g01-c8-q2-prefill-traces-20261216-r1"
PREVIOUS = dict(strong_sha256="5b1c23d1dcdbe376ee9f8279acc18d903fab72a83132bf185f045fb0ceafd471",
                release_sha256="d7f26d08083a698093e0b1daa4ed60b43cf828fd0244465b11eceeac0a3a9bd3")
BUILD = "g01-q2-mtp-ssd-identity-20261216-r1"
LABELS = ("Off", "Both")
KEYS = ("q2-mtp-a-bench", "q2-mtp-c-bench")


def controls(source, plan, executable):
    def relocate(value):
        return json.loads(json.dumps(value).replace("/"+source["label"]+"/", "/"+plan["label"]+"/"))
    for key in ("model_assets", "tokens_sha256", "boot_id", "proof", "expected",
                "storage", "cpu_limit_mc", "minimum_available_memory_bytes"):
        check(source[key] == plan[key], "changed "+key)
    check(plan["orders"] == [0, 3] and plan["assets"] == {"bench": executable}, "wrong profile scope")
    asset = relocate(source["assets"]["bench"])
    check(asset["path"] == executable["path"] and executable["identity"] ==
          dict(asset["identity"], build_id="4e70ddd519a8ef7e0aa578cba84edce3c7175385"), "wrong build")
    steps = {step["name"]: relocate(step) for step in source["work"]}
    work = [steps["preflight-bench"]]
    for i, key in enumerate(KEYS):
        step = steps[key]
        check(all(step["env"][flag] == str(i) for flag in control.FLAGS), "selector mismatch")
        step["argv"] = ["/opt/rocm/bin/rocprofv3", "--kernel-trace", "--output-format", "csv",
                        "--output-file", key, "--output-directory",
                        str(Path(step["argv"][0]).parent), "--"] + step["argv"]
        work.append(step)
    check(plan["work"] == work, "profile differs from selector control")


def signatures(path):
    # Use the complete symbol, including template variants, and all six dimensions.
    # Do not compare unstable device, queue, process or correlation IDs.
    result = []
    interned = {}
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            symbol = row["Kernel_Name"]
            shape = geometry(row)
            key = (symbol, shape)
            if key not in interned:
                digest = sha256(json.dumps(key, separators=(",", ":")).encode()).digest()
                interned[key] = (name(row), digest)
            result.append((int(row["Dispatch_Id"]), *interned[key], shape[0]))
    result.sort()
    check(all(r[0] == i for i, r in enumerate(result, 1)), "incomplete dispatch sequence")
    return result


def compare(left, right):
    check(len(left) == len(right), "different dispatch counts")
    changes = Counter()
    same = sha256()
    for (i, before, a, _), (j, after, b, _) in zip(left, right, strict=True):
        check(i == j, "unaligned dispatches")
        if a == b:
            same.update(i.to_bytes(8, "little"))
            same.update(a)
        else:
            changes[before+" to "+after] += 1
    return dict(unchanged=len(left)-sum(changes.values()), unchanged_sha256=same.hexdigest(),
                changed=dict(changes))


def verify_changes(left, right):
    """Keep reordered startup work separate from changes inside prompt calls."""
    diff = compare(left, right)
    expected = Counter({
        (dispatch.FUSED, dispatch.PANEL): 1152, (dispatch.DENSE, dispatch.PROJECTION): 1152,
        (dispatch.FENCE, dispatch.RESUME): 1472,
        ("HcQ8NormViewRegisterEvenProducer", "HcQ4ResidualProducer"): 1472,
        ("HcQ8NormViewPanelMix", "HcQ4ResidualPanelMix"): 1472,
    })
    changes = Counter()
    startup = []
    first = None
    in_prompt = False
    for (i, before, a, grid), (_, after, b, _) in zip(left, right, strict=True):
        if before == "EmbedKernel":
            first = first or i
            in_prompt = grid == 2048*256
        if a == b:
            continue
        if first is None:
            check(before.startswith("__amd_rocclr_") and after.startswith("__amd_rocclr_"),
                  "unexpected startup kernel change")
            startup.append(i)
        else:
            check(in_prompt, "change outside full prompt")
            changes[before, after] += 1
    check(first and changes == expected, "wrong selector transitions")
    check(Counter(a for _, _, a, _ in left[:first-1]) == Counter(b for _, _, b, _ in right[:first-1]),
          "startup symbol or geometry count changed")
    return dict(**diff, first_embedding=first, startup_reordered=len(startup),
                last_startup_change=max(startup, default=None), prompt_changes=sum(changes.values()))


def report(evidence):
    scope = evidence/RUN
    remote = scope/"remote"
    plan, review, record = c8_pairs.release(scope, PLAN, PREVIOUS)
    archive = evidence/control.RUN/"remote"
    check(sha(archive/"plan.json") == control.PLAN, "wrong selector control")
    baseline = control.report(evidence)
    check(all(baseline["window"][k] == v for k, v in PREVIOUS.items()), "wrong previous release")
    asset = plan["assets"]["bench"]
    controls(read(archive/"plan.json"), plan, asset)
    proof = evidence/BUILD/"isa-ssd.log"
    isa = read(proof)
    check(sha(proof) == plan["device"] and isa["candidate"] == asset["sha256"]
          and isa["control"] == baseline["device"]["control"] and isa["code_and_descriptors"]
          and isa["entries"] == 1381 and isa["images"] == 47, "provider binary mismatch")
    results = dispatch.verified_traces(scope, plan, review, archive, baseline, LABELS)
    diff = verify_changes(*(signatures(remote/(key+"_kernel_trace.csv")) for key in KEYS))
    return dict(window=record, binary=asset["sha256"], build=asset["identity"]["build_id"],
                corpus=baseline["corpus"], profiling_only=True, results=results, dispatch_diff=diff)


def table(data):
    lines = ["| MTP paths | Panel16 / fused | Resume / fence | GDN + projection (ms) | HC groups (ms) | Restores | Restore (ms) |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for label in LABELS:
        values = data["results"][label]
        ns = values["ns"]
        lines.append(f"| {label} | {values['panel']} / {values['fused']} | "
                     f"{values['resume']} / {values['fence']} | "
                     f"{(ns['recurrence']+ns['projection'])/1e6:.2f} | "
                     f"{(ns['residual']+ns['producer'])/1e6:.2f} | "
                     f"{values['restores']} | {values['restore_ns']/1e6:.2f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    result = report(args.evidence)
    if args.check_table:
        check(table(result) in args.check_table.read_text(), "MTP trace table drift")
    print(table(result) if args.table else json.dumps(result, indent=2, sort_keys=True))
