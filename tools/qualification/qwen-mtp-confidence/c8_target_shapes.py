#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare host submissions with the retained GPU trace, without transferring its timings."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import struct
import subprocess
import sys

from c1_attention import release
from c1_hc_quality import CLANG, device_payload
from c1_ssm import name, geometry
import c8_full_target as full
from c8_host_calls import host_calls
from c8_integrated_images import images, sections, compare_sections
import c8_multi_result as previous
from c8_serial_compare import intervals
from report import check, read, sha

PLAN = "654b0760136da93ded272b4672ce708869871e1c73b314a6ba9c8af6787ef8fe"
RUN = "g01-q2-c8-target-paths-20261218-r1"
PROBE = "q2-mtpnarrow-0-probe"
VECTOR = "mul_mat_vec_q8"
MEASURED = (VECTOR, "mul_mat_q8_decode_batch", "Iq2CrossSliceGate", "Q2DownRowsKernel")


def validate_images(historical, current, proof):
    """Match the old uncompressed ELF bundles against the current linked probe."""
    start = [m.start() for m in re.finditer(CLANG, historical)]
    check(len(start) == len(proof["objects"]) == 47, "unexpected HIP inventory")
    for pos, (_, parts) in zip(start, images(current, proof), strict=True):
        count, = struct.unpack_from("<Q", historical, pos+24)
        check(count == 2, "wrong target count")
        p = pos + 32
        for _ in range(count):
            offset, length, size = struct.unpack_from("<QQQ", historical, p)
            p += 24+size
        check(offset == 4096 and 0 < length <= len(historical)-pos-offset, "invalid target")
        compare_sections(sections(historical[pos+offset:pos+offset+length]), parts)
    return len(start)


def resolve(binary, calls):
    """Use only the symbol table of the hash-verified executable."""
    addresses = {s[0] for rows in calls.values() for s in rows}
    out = subprocess.check_output(["nm", "-nC", "--defined-only", binary], text=True)
    symbols = {}
    for line in out.splitlines():
        match = re.fullmatch(r"([0-9a-f]+) (\w) (.*)", line)
        if not match:
            continue
        address = int(match[1], 16)
        if address in addresses:
            check(match[2] in "dDrRV" and address not in symbols, "ambiguous HIP symbol")
            symbols[address] = match[3]
    check(symbols.keys() == addresses, "unresolved entry point")
    return symbols


def target(rows, width):
    """The draft can also have 16 positions. Its embedding is a separate boundary."""
    starts = [i for i, row in enumerate(rows) if row[0] == "EmbedKernel"]
    check(len(starts) == 2 and starts[0] == 0, "wrong embedding count")
    cut = starts[1]
    draft = Counter(x[0] for x in rows[:cut])
    body = Counter(x[0] for x in rows[cut:])
    check(draft[full.stages.DRAFT] == 1 and draft["MtpHiddenVec4Kernel"]
          and not draft["Q2DownRowsKernel"] and not body[full.stages.DRAFT]
          and not body["MtpHiddenVec4Kernel"] and body["Q2DownRowsKernel"]
          and rows[cut][2][0] == width*256, "mixed draft and target")
    return rows[cut:]


def classify(rows):
    """Identify two projections with identical vector symbols and output grids."""
    result = []
    remaining = 0
    quantized = None
    for op, symbol, shape in rows:
        if op == "quantize_q8_1":
            check(remaining == 0, "incomplete output projection")
            quantized = shape[:3]
        if op not in MEASURED:
            continue
        group = op
        if op == VECTOR and shape[0] == 81920 and "<8," in symbol:
            if not remaining:
                check(quantized in ((6144, 16, 1), (1024, 8, 1)), "unknown vector producer")
                remaining = 2 if quantized[0] == 6144 else 1
            group = "output K6144" if quantized[0] == 6144 else "shared down K640"
            remaining -= 1
            if not remaining:
                quantized = None
        result.append((group, symbol, shape))
    check(not remaining and len(result) == sum(full.EXPECTED[k] for k in MEASURED),
          "incomplete target projections")
    check(all(sum(1 for g, _, _ in result if g == x) == 96
              for x in ("output K6144", "shared down K640")), "wrong K split")
    return result


def current_sequence(binary, lines, widths):
    calls = host_calls(lines)
    entries = resolve(binary, calls)
    check(len(widths) == len(calls) == 77 and Counter(widths) == {16: 76, 15: 1},
          "unexpected full-width positions")
    reference = None
    for launches, width in zip(calls.values(), widths, strict=True):
        rows = [(name({"Kernel_Name": entries[x[0]]}), entries[x[0]], x[1:7]) for x in launches]
        body = target(rows, width)
        if width != 16:
            continue
        current = classify(body)
        if reference is None:
            reference = current
        check(current == reference, "different full-width submissions")
    return reference


def profile(path, reference):
    check(sha(path) == full.TRACE, "wrong device capture")
    rows = full.dispatch.launches(path)
    check(len(rows) == 416424 and all(i == x[0] for i, x in enumerate(rows, 1)),
          "incomplete device trace")
    targets = list(full.blocks(rows))
    check(len(targets) == 76, "wrong target count")
    wanted = {r[0] for b in targets for r in b if r[1] in (*MEASURED, "quantize_q8_1")}
    details = {}
    with path.open(newline="") as stream:
        for record in csv.DictReader(stream):
            key = int(record["Dispatch_Id"])
            if key in wanted:
                registers = tuple(int(record[n]) for n in ("VGPR_Count", "Scratch_Size", "LDS_Block_Size"))
                details[key] = (name(record), record["Kernel_Name"], geometry(record)), registers
    times = defaultdict(list)
    for block in targets:
        subset = [(details[r[0]], r[3]) for r in block if r[0] in wanted]
        mapped = classify([v[0] for v, ns in subset])
        check(mapped == reference, "host and historical kernel orders or shapes differ")
        costs = [(v[1], ns) for v, ns in subset if v[0][0] in MEASURED]
        for ident, (resources, ns) in zip(mapped, costs, strict=True):
            check(ns > 0, "invalid device duration")
            times[ident, resources].append(ns)
    report = []
    for ((group, symbol, shape), (vgpr, scratch, lds)), samples in times.items():
        check(len(samples) % len(targets) == 0, "unstable GPU resources")
        report.append(dict(operator=group, kernel=symbol.split(">(")[0]+">",
                           grid=shape[:3], block=shape[3:], vgpr=vgpr, scratch=scratch, lds=lds,
                           launches=len(samples)//len(targets), **full.summary(samples),
                           ms_per_target=sum(samples)/len(targets)/1e6))
    return sorted(report, key=lambda r: -r["ms_per_target"])


def prompt_audit(lines, grants, counts):
    turns = intervals(lines)
    check(turns == grants and [g["width"] for g in turns] == list(range(1, 9))
          and all(len(g["chunk_ends"]) == 4 for g in turns), "different serial turns")
    # Accepted drafts generate outputs without an additional decode row.
    check(len(counts) == 8 and all(c > 0 and 0 <= a <= d and c+a == 128
                                  for c, d, a in counts), "incomplete user outputs")
    decoded, proposed, accepted = map(sum, zip(*counts, strict=True))
    starts = [int(s.split()[2]) for s in lines
              if s.startswith("G01_HTTP trace ") and s.split()[3] == "3"]
    inside = sum(g["grant"] < seq < g["release"] for seq in starts for g in turns)
    check(inside == 0, "decode entered cold prompt")
    return dict(cold_turns=len(turns), chunks=sum(len(g["chunk_ends"]) for g in turns),
                decode_starts_inside=inside, decode_rows=decoded, accepted=accepted,
                proposed=proposed, output_ids=decoded+accepted)


def report(evidence):
    root, prior, old = (evidence/name for name in (RUN, previous.RUN, full.hc.RUN))
    source, control, predecessor = release(prior, previous.PLAN)
    plan, review, record = release(root, PLAN, predecessor)
    history, historic_review, _ = release(old, full.hc.PLAN)
    check(history["tokens_sha256"] == plan["tokens_sha256"] == source["tokens_sha256"]
          and historic_review["profile"]["sha256"] == full.TRACE, "changed workload")
    reference = [source["work"][i] for i in (1, 4)]
    check(plan["work"] == json.loads(json.dumps(reference).replace(previous.RUN, RUN))
          and plan["expected"] == source["expected"] and plan["model_assets"] == source["model_assets"],
          "changed decode configuration")
    remote = root/"remote"
    replay = subprocess.check_output([sys.executable, "-B", remote/"review.py", remote, PLAN])
    check(replay == (remote/"review.stdout").read_bytes() and review["diagnostic_only"],
          "independent review mismatch")
    ref = control["trials"][PROBE]
    check(all(review["trial"][k] == ref[k] for k in ("counts", "outputs", "drafted", "accepted"))
          and review["frontiers"] == control["probes"][PROBE]["frontiers"],
          "changed outputs or final prompt state")
    receipt = root/"probe-compact.json"
    check(sha(receipt) == plan["qualification"]["probe_receipt"], "changed image inventory")
    proof = read(receipt)
    payload = device_payload(remote/"probe", proof)
    check(payload == device_payload(prior/"remote/bench", read(prior/"bench-compact.json")),
          "bench and observer images differ")
    count = validate_images((old/"remote/bench").read_bytes(), payload, proof)
    lines = (remote/(PROBE+".stderr")).read_text().splitlines()
    audit = prompt_audit(lines, review["grants"], ref["counts"])
    widths = [int(s.split("=")[-1]) for s in lines
              if s.startswith("LIE_QWEN_MTP_BATCH_WITNESS sessions=8 ")]
    sequence = current_sequence(remote/"probe", lines, widths)
    table = profile(old/"remote"/(full.hc.NAMES[0]+"_kernel_trace.csv"), sequence)
    return dict(diagnostic_only=True, scope=RUN, release=record, build=plan["qualification"]["source"],
                trace_sha256=full.TRACE, historical_build=history["assets"]["bench"]["identity"]["build_id"],
                matching_images=count, matching_submissions=76*len(sequence),
                grants=review["grants"], observed_launches=review["submissions"],
                historical_timing_only=table, **audit)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    print(json.dumps(report(cli.parse_args().evidence), sort_keys=True, indent=2))
