# SPDX-License-Identifier: MIT
"""Require a single joined Q2 down only on sixteen-position target verifications."""
from collections import Counter


def layer(width, joined):
    if width not in (15, 16):
        raise ValueError("unexpected verifier width")

    def down(n):
        slots = n*10
        return [("quantize_q8_1", (1024, 1, slots)),
                ("Q2DownRowsKernel", (20480, 8, (slots+7)//8))]

    def epilogue(n):
        return [("MoeEpilogueKernel", (256*n, 10, 1))]

    gate = [("quantize_q8_1", (2560, 1, width)), ("Iq2CrossSliceGate", (20480, 10*width, 1))]
    if joined and width == 16:
        return gate + down(16) + epilogue(8)*2
    tail = width-8
    return gate + down(8) + epilogue(8) + down(tail) + epilogue(tail)


def check_launches(launches, names, width, joined):
    """The predictor can have the same embedding extent as the target."""
    rows = [(names.get(offset), (x, y, z)) for offset, x, y, z, *_ in launches]
    starts = [i for i, (op, _) in enumerate(rows) if op == "EmbedKernel"]
    if len(starts) != 2 or starts[0] != 0 or rows[starts[1]][1] != (width*256, 1, 1):
        raise ValueError("missing draft or target")
    cut = starts[1]
    draft = "MtpAddEmbeddingVec4Kernel"
    if (sum(op == draft for op, _ in rows[:cut]) != 1
            or any(op == draft for op, _ in rows[cut:])
            or any(op == "Q2DownRowsKernel" for op, _ in rows[:cut])):
        raise ValueError("mixed predictor and verifier")
    observed = [(op, grid) for op, grid in rows[cut:] if op in
                ("Iq2CrossSliceGate", "Q2DownRowsKernel", "MoeEpilogueKernel")
                or (op == "quantize_q8_1" and grid[2] > 1)]
    if observed != layer(width, joined)*48:
        raise ValueError("wrong quantizer, down grid or per-slice epilogue")
    return Counter(op for op, _ in observed)


def review_down16(root, pin, trials, probes, names, parse, transition, ownership, summary):
    controls = ["q2-mtpnarrow-0-probe", "q2-mtpnarrow-1-probe"]
    if list(trials) != controls or list(probes) != controls:
        raise ValueError("changed control order")
    results = []
    for joined, key in enumerate(controls):
        lines = (root/(key+".stderr")).read_text().splitlines()
        calls = transition(lines, narrow=True)
        proof = summary(pin, trials[key], probes[key], lines, ownership(lines), calls)
        widths = [c["target"] for c in calls if c["width"] == 8]
        if widths != [16]*76+[15]:
            raise ValueError("changed effective credits")
        counts = Counter()
        for launches, width in zip(parse(lines).values(), widths, strict=True):
            counts.update(check_launches(launches, names, width, joined))
        results.append(dict(counts=dict(counts), grants=proof["grants"],
                            frontiers=proof["frontiers"], outputs=trials[key]["outputs"]))
    if any(results[0][field] != results[1][field] for field in ("grants", "frontiers", "outputs")):
        raise ValueError("changed prompt or decode result")
    return dict(plan_sha256=pin, diagnostic_only=True, controls=results)


def entry_points(binary, leaf):
    """Freeze the HIP entries in this executable before running the probe."""
    import re
    import subprocess
    wanted = {"EmbedKernel", "MtpAddEmbeddingVec4Kernel", "quantize_q8_1",
              "Iq2CrossSliceGate", "Q2DownRowsKernel", "MoeEpilogueKernel"}
    out = subprocess.check_output(["nm", "-nC", "--defined-only", binary], text=True)
    symbols = {}
    counts = Counter()
    for line in out.splitlines():
        match = re.fullmatch(r"([0-9a-f]+) (\w) (.+)", line)
        if not match:
            continue
        address = int(match[1], 16)
        counts[address] += 1
        if match[2] in "dDrRV" and any(n in match[3] for n in wanted):
            key = leaf({"Kernel_Name": match[3]})
            if key in wanted:
                symbols[address] = key
    if set(symbols.values()) != wanted or any(counts[a] != 1 for a in symbols):
        raise ValueError("unresolved or ambiguous HIP entry")
    return symbols
