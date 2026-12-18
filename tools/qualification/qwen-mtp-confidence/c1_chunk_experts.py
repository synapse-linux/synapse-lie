#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare typed layer-zero expert operands across controlled chunk and precision changes."""
import argparse
import json
from pathlib import Path
import re

import c1_chunk_rows as rows
from c1_attention import release
from c1_decode_seam import check_chunks
from c1_prompt_io import check_storage
from report import check, read, sha

PLAN = "691d4b0940fb417a553e64469d03c5b3b766fa0dd58ec5c4eec7e63b92549b8b"
RUN = "g01-qwen-chunk-experts-20261218-r1"
STAGES = {"projection": 2560, "router": 513, "routes": 10, "weights": 10,
          "shared": 2560, "gate": 6400, "down": 25600, "residual": 10240}
CASES = {"q2": ["auto-2048", "auto-512", "eager-2048", "wide32-2048"],
         "q4": ["auto-2048", "auto-512", "mmq-2048"]}


def captures(lines, chunk):
    parts, modes, consumers = {}, [], []
    block = 0
    for line in lines:
        if line.startswith("G01_CHUNK "):
            block += chunk
        if line.startswith(("G01_MOE ", "G01_RETIRE ")):
            tag, *fields = line.split()
            first, count, *rest = map(int, fields)
            check(first == block and count == chunk, "mode outside active chunk")
            if tag == "G01_MOE":
                iq2, compact, mxfp4, keep, epilogue, mixed = rest
                modes.append(dict(iq2=iq2, compact=compact, mxfp4=mxfp4, keep=keep,
                                  epilogue=epilogue, mixed=mixed))
            else:
                pending, resume, half, wide, splits = rest
                consumers.append(dict(pending=pending, resume=resume, half=half, wide=wide,
                                      splits=splits))
        if line.startswith("G01_EXPERT "):
            _, name, pos, width, size, digest, narrowed = line.split()
            i, w, sz = map(int, (pos, width, size))
            check(w == STAGES.get(name, 0) or (name == "inject" and w > 0 and w % 4 == 0),
                  "wrong stage dimensions")
            check(sz == 4 or (sz == 2 and name in ("gate", "down")), "word size")
            check(re.fullmatch(r"[a-f0-9]{64}", digest), "digest")
            if name in ("gate", "down") and sz == 4:
                check(re.fullmatch(r"[a-f0-9]{64}", narrowed), "missing half comparison")
            else:
                check(narrowed == "-", "unexpected half comparison")
            check(i % 64 == 0 and block <= i < block+chunk and (name, i) not in parts,
                  "missing or duplicated position")
            parts[name, i] = (w, sz, digest, narrowed)
    check(block == 2048 and len(modes) == len(consumers) == 2048//chunk, "missing layer")
    check(set(parts) == {(name, i) for name in (*STAGES, "inject") for i in range(0, 2048, 64)},
          "missing spans")
    for (name, i), (width, size, _, _) in parts.items():
        route = modes[i//chunk]
        if name == "inject":
            check(width == 4*consumers[i//chunk]["splits"], "wrong injection layout")
        if name in ("gate", "down"):
            half = route["mxfp4" if name == "gate" else "compact"]
            check(size == (2 if half else 4), "word size and route disagree")
    return parts, modes, consumers


def compare(parts, other):
    """Report mixed storage separately from matching bits after host rounding."""
    out = {}
    check(parts.keys() == other.keys() and parts, "different stages")
    for name in sorted({k for k, _ in parts}):
        rows_a = [parts[name, i] for i in range(0, 2048, 64)]
        rows_b = [other[name, i] for i in range(0, 2048, 64)]
        shapes = {(a[:2], b[:2]) for a, b in zip(rows_a, rows_b, strict=True)}
        check(len(shapes) == 1, "type changes within a prompt")
        (wa, sa), (wb, sb) = shapes.pop()
        data = dict(widths=[wa, wb], bytes_per_word=[sa, sb])
        if wa == wb and sa == sb:
            data["unequal"] = sum(a[2] != b[2] for a, b in zip(rows_a, rows_b, strict=True))
        elif wa == wb and name in ("gate", "down"):
            check({sa, sb} == {2, 4}, "expected F16 and F32")
            data["unequal_after_rounding"] = sum(
                a[2 if sa == 2 else 3] != b[2 if sb == 2 else 3]
                for a, b in zip(rows_a, rows_b, strict=True))
        out[name] = data
    return out


def ids(a, b):
    check(len(a) == len(b) == 128, "truncated stream")
    changed = [i+1 for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
    return dict(first=changed[0] if changed else None, different=len(changed))


def report(evidence):
    base = evidence / rows.RUN
    root = evidence / RUN
    original, prior, previous = release(base, rows.PLAN)
    plan, review, record = release(root, PLAN, previous)
    proof = read(root / "proof.json")
    parent = read(base / "proof.json")
    check(plan["source_plan"] == rows.PLAN and
          plan["baseline_captures"] == {k:v for k,v in prior["captures"].items() if "-ar-" in k}
          and all(plan[k] == original[k] for k in ("model_assets", "tokens_sha256", "storage")),
          "original inputs")
    check(sha(root / "proof.json") == plan["build_receipt_sha256"]
          and sha(base / "proof.json") == original["build_receipt_sha256"]
          and proof["hip"] == parent["hip"] and len(proof["hip"][1]) == 47
          and proof["sha256"]["native"] == parent["sha256"]["native"]
          and proof["source"] == parent["source"] == rows.control.BUILD
          and proof["identity"] == parent["identity"]
          and proof["sha256"]["bench"] == plan["assets"]["bench"]["sha256"]
          and proof["sha256"]["probe"] == sha(root / "probe.c")
          and all(sha(root / f) == h for f, h in proof["observer"].items()), "changed host probe")
    out = dict(window=record, build=proof["source"], hip_bundles=47, rows_per_span=64, models={})
    phases = {w["name"]: w for w in plan["work"]}
    check(len(phases) == len(plan["work"]) == 8, "wrong window")
    for model, cases in CASES.items():
        summary, operands, outputs = {}, {}, {}
        for case in cases:
            variant, size = case.split("-")
            chunk = int(size)
            key = f"probe-{model}-ar-{case}"
            spec = json.loads(json.dumps(phases[key]).replace(RUN, rows.RUN)
                              .replace("-"+variant+"-", "-auto-"))
            check(spec["env"].pop("G01_FIRST_EXPERT", "auto") == variant and spec in original["work"],
                  "unmatched variant")
            remote = root / "remote"
            lines = (remote/(key+".stderr")).read_text().splitlines()
            check_storage(lines, False)
            check(check_chunks(lines, "ar", chunk) == 0, "prediction in AR")
            operands[case], modes, retire = captures(lines, chunk)
            check(all(bool(route["iq2"]) == (model == "q2") for route in modes), "wrong model")
            events = list(map(json.loads, (remote/(key+".jsonl")).read_bytes().splitlines()))
            job, = [e for e in events if e["event"] == "job"]
            outputs[case] = job["output_ids"]
            if variant == "auto":
                check(review["captures"][key] == prior["captures"][key], "changed control")
                spans, _ = rows.samples((base/"remote"/(key+".stderr")).read_text().splitlines(), "ar", chunk)
                for name in ("projection", "weights", "routes", "residual"):
                    check(all(operands[case][name, i][2] == spans[0, name, i] for i in range(0, 2048, 64)),
                          "control span mismatch")
            summary[case] = dict(dispatch=modes, retirement=retire)
        for case in cases:
            for ref in ("auto-512", "auto-2048"):
                if ref == case:
                    continue
                change = compare(operands[case], operands[ref])
                check(all(change[name]["unequal"] == 0 for name in ("projection", "routes", "weights")),
                      "changed input or expert assignment")
                left, right = (review["captures"][f"probe-{model}-ar-{tag}"]["frontier"]
                               for tag in (case, ref))
                summary[case][ref] = dict(spans=change, output=ids(outputs[case], outputs[ref]),
                                          same_logits=left["logits"] == right["logits"],
                                          same_state=left["state_sha256"] == right["state_sha256"])
        out["models"][model] = summary
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(json.dumps(report(parser.parse_args().evidence), sort_keys=True, indent=2, allow_nan=False))
