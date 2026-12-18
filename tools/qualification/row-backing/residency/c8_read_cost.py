#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconstruct the maximum page demand per independent C8 prefix, offline."""
import json
from pathlib import Path
import sys

import geometry as g
from c8_q4_prompt import INPUT, PARENT, digest, read, require


def slices(tokens):
    """Each user starts from EOS. No history is carried across user boundaries."""
    vec = g.vectors()
    require(len(tokens) == 8*g.CHUNK, "expected eight physical slices")
    for i in range(8):
        rows, = g.windows(tokens[i*g.CHUNK:(i+1)*g.CHUNK], vec)
        yield rows, g.pages(rows)


def footprint(tokens, first):
    covered = set()
    blocks = []
    for i, (rows, pages) in enumerate(slices(tokens)):
        if not i:
            require(sorted(rows) == first, "first slice differs from original row fixture")
        blocks.append(dict(user=i, rows=len(rows), pages=len(pages), earlier=len(pages & covered),
                           row_sha256=g.digest(rows), page_sha256=g.digest(pages),
                           signature=g.signature(sorted(pages))))
        covered.update(pages)
    return dict(blocks=blocks, unique_pages=len(covered), page_bytes=g.PAGE, row_bytes=g.STRIDE)


def report(evidence, validation):
    first = evidence/"g01-unified-ple-hold-20261216-r1/rows.json"
    source = evidence/PARENT/"remote/tokens.json"
    probe = validation/"g01-halo-q4-c8-cross-2026-12-17.json"
    data = read(probe)
    require(data["diagnostic"] and data["inputs"] == INPUT == digest(source)
            and g.sha(first) == g.FIRST and digest(probe) == digest(evidence/data["label"]/"result.log"),
            "input or diagnostic drift")
    out = footprint(read(source)[:8*g.CHUNK], read(first)["pp"])
    out.update(inputs=INPUT, reference=digest(probe), first=g.FIRST,
               schema="g01.q4.c8.pages.v1", observed_residency=False)
    observations = []
    for name in data["receipt"]["order"]:
        for chunk, block in zip(data["runs"][name]["chunks"], out["blocks"], strict=True):
            require(chunk["user"] == block["user"], "unexpected user order")
            observations.append(dict(run=name, user=chunk["user"], read_bytes=chunk["read_bytes"],
                                     wait_ns=chunk["wait_ns"], logical=chunk["rchar"],
                                     all_pages_bytes=block["pages"]*g.PAGE))
    require(len(observations) == 32, "incomplete timing join")
    out["observations"] = observations
    return out


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1]), Path(sys.argv[2])), indent=2, sort_keys=True))
