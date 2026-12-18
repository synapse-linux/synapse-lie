#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay matched PP2048 activation spans without publishing raw model data."""
import argparse
import json
import math
from pathlib import Path
import re
import struct

import c1_decode_seam as control
from c1_attention import release
from c1_prompt_io import check_storage
from report import check, read, sha

PLAN = "6bd4e24769737afa2c756543e6aa57a97b4bdf2df472b81d73f00b643ec7e27b"
RUN = "g01-qwen-chunk-rows-20261218-r1"
COMMON = {"input": 10240, "z": 6144, "alpha": 96, "conv": 10240,
          "gdn": 6144, "projection": 2560}
EXTRA = {"routes": 10, "weights": 10, "ffn": 2560, "residual": 10240}


def samples(lines, mode, chunk):
    """Match physical positions across chunks. A fused FFN may omit a standalone result."""
    spans, vectors = {}, {}
    block = 0
    for line in lines:
        if line.startswith("G01_CHUNK "):
            block += chunk
        if not line.startswith(("G01_SPAN ", "G01_VECTOR ")):
            continue
        tag, layer, name, first, width, size, data = line.split()
        layer, first, width, size = map(int, (layer, first, width, size))
        dims = COMMON if layer else COMMON | EXTRA
        check(layer in (0, 1) and width == dims.get(name) and size == (2 if name == "gdn" else 4),
              "unexpected stage or layout")
        check(block <= first < block + chunk <= 2048, "position outside submitted chunk")
        if tag == "G01_SPAN":
            key = (layer, name, first)
            check(first % 64 == 0 and key not in spans and re.fullmatch(r"[a-f0-9]{64}", data),
                  "bad span")
            spans[key] = data
        else:
            check(layer == 0 and (name, first) not in vectors and len(data) == 2*width*size,
                  "bad sample")
            vectors[name, first] = bytes.fromhex(data)
    expected = {(layer, name) for layer in (0, 1) for name in COMMON}
    expected.update((0, name) for name in EXTRA if name != "ffn" or (0, name, 0) in spans)
    check(block == 2048 and set(spans) == {(l, s, i) for l, s in expected for i in range(0, 2048, 64)},
          "incomplete coverage")
    check(set(vectors) == {(s, i) for l, s in expected for i in (0, 2047)
                           if l == 0 and mode == "ar" and s not in ("input", "routes")},
          "incomplete numeric sample")
    return spans, vectors


def errors(a, b, size):
    """Measure only the sampled vectors, including exact word mismatches."""
    check(size in (2, 4) and len(a) == len(b) > 0 and len(a) % size == 0, "inconsistent vectors")
    n = len(a) // size
    fmt = f"<{n}" + ("e" if size == 2 else "f")
    x, y = struct.unpack(fmt, a), struct.unpack(fmt, b)
    check(all(map(math.isfinite, x)) and all(map(math.isfinite, y)), "non-finite sample")
    diff = [abs(u-v) for u, v in zip(x, y, strict=True)]
    return dict(words=n, changed=sum(a[i:i+size] != b[i:i+size] for i in range(0, len(a), size)),
                max_abs=max(diff), rms=math.sqrt(math.fsum(v*v for v in diff)/n))


def label_scratch(capture, model):
    """The recorded ffn address is scratch, not necessarily a materialized output."""
    spans, vectors = capture
    if model == "q2":
        # Both IQ2 epilogues hand expert rows to CombinePrepared. The old
        # attention output stays in s_.block_out until that consumer runs.
        check(all(spans[0, "ffn", i] == spans[0, "projection", i] for i in range(0, 2048, 64)),
              "unexpected IQ2 block buffer")
        check(all(vectors["ffn", i] == vectors["projection", i] for i in (0, 2047)),
              "unexpected IQ2 sample")
        return ({k: v for k, v in spans.items() if k[1] != "ffn"},
                {k: v for k, v in vectors.items() if k[0] != "ffn"})
    check(model == "q4", "unsupported model")
    return capture


def compare(whole, split):
    """Full-coverage span hashes and two numeric rows are different observations."""
    a, va = whole
    b, vb = split
    report = {}
    for layer, name in sorted({k[:2] for k in a.keys() | b.keys()}):
        if (layer, name, 0) not in a.keys() & b.keys():
            check((layer, name) == (0, "ffn"), "unpaired stage")
            report["0.block_scratch"] = {"absent_chunk": 512 if (0, "ffn", 0) in a else 2048}
            continue
        changed = [i for i in range(0, 2048, 64) if a[layer, name, i] != b[layer, name, i]]
        stats = dict(changed_spans=len(changed), first_span=changed[0] if changed else None)
        if layer == 0 and name not in ("input", "routes"):
            for i in (0, 2047):
                stats[str(i)] = errors(va[name, i], vb[name, i], 2 if name == "gdn" else 4)
                check(not stats[str(i)]["changed"] or i//64*64 in changed, "sample disagrees with span")
        report[f"{layer}.{name if name != 'ffn' else 'block_scratch'}"] = stats
    return report


def report(evidence):
    oldroot = evidence / control.RUN
    root = evidence / RUN
    old, baseline, previous = release(oldroot, control.PLAN)
    plan, review, record = release(root, PLAN, previous)
    check(plan["source_plan"] == control.PLAN and
          plan["work"] == json.loads(json.dumps(old["work"]).replace(control.RUN, RUN)) and
          all(old[k] == plan[k] for k in ("model_assets", "tokens_sha256", "storage")) and
          review["captures"] == plan["baseline_captures"] == baseline["captures"], "different workload")
    proof = read(root / "proof.json")
    original = read(oldroot / "proof.json")
    check(sha(root / "proof.json") == plan["build_receipt_sha256"]
          and sha(oldroot / "proof.json") == old["build_receipt_sha256"]
          and proof["hip"] == original["hip"] and len(proof["hip"][1]) == 47
          and proof["source"] == control.BUILD and proof["identity"] == original["identity"]
          and proof["sha256"]["bench"] == plan["assets"]["bench"]["sha256"]
          and proof["sha256"]["native"] == original["sha256"]["native"]
          and proof["sha256"]["probe"] == sha(root / "probe.c")
          and all(sha(root / f) == h for f, h in proof["observer"].items()), "changed observation")
    result = dict(window=record, build=control.BUILD, hip_bundles=47, probes=8, rows_per_span=64,
                  sample_positions=[0, 2047], models={})
    for model in ("q2", "q4"):
        pairs = []
        for chunk in (2048, 512):
            captured = {}
            for mode in ("ar", "mtp"):
                key = f"probe-{model}-{mode}-auto-{chunk}"
                current = root / "remote" / (key+".stderr")
                prior = oldroot / "remote" / current.name
                lines = current.read_text().splitlines()
                check_storage(lines, False)
                check(control.check_chunks(lines, mode, chunk) == review["captures"][key]["drafts"],
                      "predictor activity")
                prefixes = ("G01_PART ", "G01_HC ", "G01_PANEL ", "G01_DRAFT ", "G01_KEY ", "G01_CHUNK ")
                check([x for x in lines if x.startswith(prefixes)] ==
                      [x for x in prior.read_text().splitlines() if x.startswith(prefixes)],
                      "observer changed archived state or host route")
                captured[mode] = samples(lines, mode, chunk)
            check(captured["ar"][0] == captured["mtp"][0], "draft mode changed a prompt span")
            pairs.append(label_scratch(captured["ar"], model))
        result["models"][model] = compare(*pairs)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(json.dumps(report(parser.parse_args().evidence), sort_keys=True, indent=2, allow_nan=False))
