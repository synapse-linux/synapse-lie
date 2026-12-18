#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the Q4 ordered F32 bitmap branch with release-size masks."""
from argparse import ArgumentParser
import json
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile

import c1_index_walk as layout
import c1_index_storage as storage
import c1_q4_quad_walk as base
from c1_bitmap_stages import stages, difference, emit
from c1_attention import release
from report import check, read, sha

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from amdgpu_metadata import read_kernel_notes
from hip_codeobjects import extract_codeobjects

RUN = "g01-q4-sparse-dpp-walk8k-20261216-r1"
PLAN = "3592c94bfd043a2d3f4fbfe9413e828ca6dd44bf8a2f33de4a1e2d2f5617a394"
BUILD = "g01-q4-sparse-dpp-build-20261216-r1"
BEFORE = "g01-q4-index-storage-observe-20261216-r1"
PREDECESSOR = "8a2ec12f0dfb53611f9abdb847e96b5bf479ec1969812048399e87b7d40e171e"
SWITCH = "LIE_DIAG_F32_BITMAP_DPP"
LEAVES = ("AttentionScalarHeadTriple", "AttentionScalarHeadTripleBitmapDpp")
DENSE = ("AttentionScalarHeadQuadScatterAr", "AttentionScalarHeadTripleDenseFinalized")
Q2_DENSE = (DENSE[0], "AttentionScalarHeadQuadScatter")
NUMERIC = [dict(start=n, words=2048*24*256, mask_stride=(262273+127)//128, differences=0)
           for n in (2048, 4096, 6144)]


def device_image(program):
    """Check both entry points in the same AMDGPU ELF, without relying on filename or YAML."""
    with tempfile.TemporaryDirectory() as tmp:
        objects = extract_codeobjects(program, Path(tmp)/"gpu")
        check(len(objects) == 47, "unexpected HIP inventory")
        symbols = ["_ZN3lie8qwen_hip9attention"+str(len(k))+k+"EPKfPK6__halfS6_PKjjPfS8_" for k in LEAVES]
        obj, = [file for file in objects if symbols[1].encode() in file.read_bytes()]
        notes = subprocess.check_output(["llvm-readelf", "--notes", obj], text=True)
        asm = subprocess.check_output(["llvm-objdump", "-d", "--no-show-raw-insn", obj], text=True)
        results = {}
        for name, sym in zip(LEAVES, symbols, strict=True):
            fields = read_kernel_notes(notes, sym)["fields"]
            check(fields[".vgpr_count"] > 0 and fields[".wavefront_size"] == 32 and
                  fields[".max_flat_workgroup_size"] == 256 and not fields[".private_segment_fixed_size"]
                  and not fields[".vgpr_spill_count"] and not fields[".sgpr_spill_count"], "resource drift")
            start = "<"+sym+">:"
            check(asm.count(start) == 1, "missing or ambiguous code")
            body = re.split(r"(?m)^[0-9a-f]+ <[^>]+>:", asm.split(start)[1], maxsplit=1)[0]
            ops = re.findall(r"(?m)^\t+([a-z][a-z0-9_.]*)", body)
            counts = {key: sum(op.startswith(key) for op in ops) for key in
                      ("ds_bpermute", "v_permlane", "v_add_f32_dpp", "s_barrier", "v_fma")}
            check(ops.count("s_endpgm") == 1 and counts["v_fma"] and counts["s_barrier"], "incomplete code")
            results[name] = dict(metadata=fields, sites=counts, instructions=len(ops))
        a, b = [v["sites"] for v in results.values()]
        check(a["ds_bpermute"] > b["ds_bpermute"] and a["v_permlane"] < b["v_permlane"]
              and a["v_add_f32_dpp"] < b["v_add_f32_dpp"], "DPP path missing")
        return dict(image_sha256=sha(obj), leaves=results)


def protocol(plan, parent):
    check(plan["label"] == RUN and plan["source_plan"] == base.PLAN and
          plan["orders"] == base.ORDERS and plan["qualification"] == base.GATE and
          not plan["rehearsal"] and not plan["future_grant"], "wrong scope")
    for field in ("tokens_sha256", "model_assets", "expected_counts", "archived_outputs",
                  "isa_receipt_sha256", "cpu_limit_mc", "minimum_available_memory_bytes", "time_limit_s",
                  "lease_policy", "leases"):
        check(plan[field] == parent[field], "unexpected "+field)
    old = json.loads(json.dumps(parent).replace(base.RUN, RUN))
    check(plan["assets"]["bench"] == old["assets"]["bench"], "different production binary")
    test = plan["assets"]["prior"]["path"]
    check(test == old["assets"]["prior"]["path"], "fixture path")
    work = old["work"]
    for step in work[2:]:
        arm = step["name"].split("-")[3]
        step["env"].pop("LIE_DIAG_F32_LONG_QUAD", None)
        step["env"][SWITCH] = "1" if arm == "current" else "0"
        step["argv"] = [old["assets"]["bench"]["path"] if item == test else item for item in step["argv"]]
    work.insert(2, dict(name="numeric", argv=[test], env={}, timeout_s=90))
    check(work == plan["work"] and len(work) == 23, "order, numerical gate or invocation")


def verify_build(evidence, remote, plan):
    proof = evidence/BUILD/"proof.json"
    values = read(proof)
    check(sha(proof) == plan["fixture_sha256"] and sha(HERE/"c1_bitmap_fixture.c") == values["source"]
          and values["production"] == sha(remote/"bench") and values["sha256"] == sha(remote/"prior")
          and values["identity"] == plan["assets"]["prior"]["identity"], "different fixture source or executable")
    for key in ("bench", "prior"):
        check(read(remote/f"preflight-{key}.stdout") == plan["assets"][key]["identity"], "masked identity")
    observed = [json.loads(v) for v in (remote/"numeric.stdout").read_bytes().splitlines()]
    check(observed == NUMERIC, "changed operands or numerical mismatch")
    image = device_image(remote/"bench")
    check(image == device_image(remote/"prior"), "different attention image in fixture")
    return dict(**image, numeric=observed, fixture=values, production=plan["assets"]["bench"]["identity"])


def normalized(region, mode, arm, index, witness, model="q4"):
    """Check all grids. Only the exact three-head sparse symbol may change."""
    dense = {"q4": DENSE, "q2": Q2_DENSE}[model]
    selected = LEAVES[base.ARMS.index(arm)] if index else dense[tuple(base.ORDERS).index(mode)]
    names = [base.symbol(row) for row in region]
    check([k for k in names if k.startswith("AttentionScalarHead")] == [selected]*12,
          "unexpected attention path")
    counts = dict(bitmap=names.count(LEAVES[1]), original=names.count(LEAVES[0]),
                  quad=sum(names.count(k) for k in Q2_DENSE), launches=len(names))
    check(counts == witness, "independent route counts")
    normalized_rows = []
    for row, name in zip(region, names, strict=True):
        if name == selected:
            x = 1536 if selected in Q2_DENSE else 2048
            check(base.geometry(row) == (x, 2048, 1, 256, 1, 1), "different grid")
            if index:
                check([int(row[key]) for key in ("VGPR_Count", "Scratch_Size", "LDS_Block_Size")] ==
                      [128, 0, 16896], "bitmap launch resources")
                row = dict(row, Kernel_Name=row["Kernel_Name"].replace("::"+selected+"(", "::"+LEAVES[0]+"("))
        normalized_rows.append(row)
    return base.trace.signature(normalized_rows)


def profile(remote, key, mode, arm, plan, reviewed, model):
    path = remote/(key+"_kernel_trace.csv")
    check(sha(path) == reviewed["sha256"], "changed trace")
    base.walk.jobs(remote/(key+".jsonl"), False, plan["archived_outputs"], plan["expected_counts"][model+"-"+mode])
    blocks = base.trace.blocks(base.read_trace(path), 4)
    result = []
    for i, ((region, span), witness) in enumerate(zip(blocks, reviewed["blocks"], strict=True)):
        sig = normalized(region, mode, arm, i, witness, model)
        result.append(dict(**stages(region, span), trace_sha256=reviewed["sha256"],
                           normalized=sig, launches=len(region)))
    return result


def verdict(pairs, i):
    labels = [dict(zip(base.walk.ARMS, (row[arm][i] for arm in base.ARMS), strict=True)) for row in pairs]
    out = base.walk.rates(labels, base.GATE, i > 0)
    out["timing_pass"] &= min(out["pp"]["paired_pct"]) >= -base.GATE["max_later_loss_pct"]
    for phase in ("pp", "tg"):
        rates = out[phase]
        for tag, arm in zip(base.walk.ARMS, base.ARMS, strict=True):
            rates[arm] = rates.pop(tag)
            rates[arm+"_median"] = median(rates[arm])
    return dict(out, frontier=(i+1)*2048)


def compare(remote, plan, tokens, sealed, mode, model="q4", *, control_build=None):
    runs, pairs, profiles = {}, [], {}
    counts = plan["expected_counts"][model+"-"+mode]
    build = plan["assets"]["bench"]["identity"]["build_id"]
    layout_tag = None
    for letter in "abcd":
        pair = {}
        for arm in base.ARMS:
            key = f"timing-{model}-{mode}-{arm}-{letter}"
            revision = control_build if arm == "control" and control_build else build
            pair[arm], points = base.clocks(remote, key, revision, tokens, plan["archived_outputs"],
                                            counts, sealed["runs"][key])
            lines = (remote/(key+".stderr")).read_text().splitlines()
            settings = layout.bindings(lines)
            layout_tag = settings if layout_tag is None else layout_tag
            check(layout_tag == settings, "backing or panel drift")
            reservation = storage.admitted(lines, mode, False)
            runs[key] = dict(points=points, session_bytes=reservation,
                             **base.ref.pressure(read(remote/(key+"-exit.json"))))
        pairs.append(pair)
    frontiers = [verdict(pairs, i) for i in range(4)]
    for f, reviewed in zip(frontiers, sealed["timing"][mode], strict=True):
        check(reviewed == dict(pp=f["pp"]["paired_pct"], tg=f["tg"]["paired_pct"],
                               passed=f["timing_pass"]), "independent verdict")
    for arm in base.ARMS:
        key = f"trace-{model}-{mode}-{arm}"
        profiles[arm] = profile(remote, key, mode, arm, plan, sealed["traces"][key], model)
    comparisons = []
    for a, b in zip(*profiles.values(), strict=True):
        check(a["normalized"] == b["normalized"], "other launches changed")
        comparisons.append(difference(a, b))
    return dict(order=plan["orders"][mode], frontiers=frontiers, runs=runs, profiles=profiles,
                delta=comparisons, bindings=layout_tag, whole_pp=layout.contrast(pairs),
                timing_pass=all(v["timing_pass"] for v in frontiers))


def verify_review(root, plan, sealed, *, traces=4):
    remote = root/"remote"
    check(sha(root/"window.py") == plan["runner_sha256"] and sha(root/"submit.py") == plan["submit_sha256"]
          and sha(root/"offline-review.json") == sha(remote/"review.stdout")
          and sealed["route"] and sealed["exact"] and len(sealed["runs"]) == 16 and len(sealed["traces"]) == traces,
          "missing or altered review")


def report(evidence):
    root = evidence/RUN
    remote = root/"remote"
    _, _, predecessor = release(evidence/BEFORE, PREDECESSOR)
    plan, sealed, window = release(root, PLAN, predecessor)
    check(sha(evidence/base.RUN/"plan.json") == base.PLAN, "changed parent plan")
    parent = read(evidence/base.RUN/"plan.json")
    protocol(plan, parent)
    verify_review(root, plan, sealed)
    tokens = read(remote/"tokens.json")
    base.verify_reference(evidence, plan, tokens)
    build = verify_build(evidence, remote, plan)
    modes = {mode: compare(remote, plan, tokens, sealed, mode) for mode in base.ORDERS}
    verdict_all = all(row["timing_pass"] for row in modes.values())
    check(verdict_all == sealed["timings_ok"], "aggregate verdict mismatch")
    peak = max(row["peak_cpu_mc"] for row in read(remote/"strong-closure.json")["phases"].values())
    check(peak <= plan["cpu_limit_mc"], "temperature")
    return dict(window=window, build=build, gate=base.GATE, peak_cpu_mc=peak, timing_pass=verdict_all,
                tokens_sha256=plan["tokens_sha256"], output_ids_checked=len(sealed["runs"])*4*128, modes=modes)


def table(data):
    for line in base.table(data):
        yield line.replace("| ", "| Bitmap ", 1)
    for mode, series in data["modes"].items():
        for i, delta in enumerate(series["delta"]):
            cells = [f"Bitmap device {mode.upper()} {2*(i+1)}K"]
            for arm in base.ARMS:
                block = series["profiles"][arm][i]
                cells.append(f'{block["stages"]["Attention"]["ns"]/1e6:.2f}')
            cells.extend(f'{delta[k]/1e6:+.2f}' for k in ("attention_ns", "rest_ns", "gaps_ns", "span_ns"))
            yield "| " + " | ".join(cells) + " |"


def render(description, evaluate, label):
    parser = ArgumentParser(description=description)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--check-table", type=Path)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--stages", action="store_true")
    output.add_argument("--table", action="store_true")
    args = parser.parse_args()
    result = evaluate(args.evidence)
    rows = [r.replace("| Bitmap ", f"| {label} ", 1) for r in table(result)]
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in rows:
            check(lines.count(row) == 1, "stale or duplicate row "+row)
    if args.stages:
        emit(result, sys.stdout)
    elif args.table:
        print("\n".join(rows))
    else:
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    render(__doc__, report, "Bitmap")
