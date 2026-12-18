#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Freeze both teacher-forcing streams from verified retained, unmodified inputs."""
from pathlib import Path
import sys

from choice_result import corrected_review, outputs
from choice_review import INPUT, PARENT, digest, id_hash, read, require
from choice_stage import LABEL


def streams(evidence):
    previous = evidence/LABEL
    corrected_review(previous)
    root = previous/"remote"
    tokens = evidence/PARENT/"remote/tokens.json"
    require(digest(tokens) == INPUT and digest(root/"base-a.jsonl") ==
            "68ded45472cbc607b160101180089b5222400112026feabb450ec06bfb71f22b", "source")
    ids = read(tokens)
    a, b = [outputs(root, "base-"+order) for order in ("a", "b")]
    require(a == b and len(a) == 10 and len(ids) == 20480, "reference")
    reference = [v[:7] for v in a[:9]]
    corpus = [ids[k:k+128] for k in range(2048, 20480, 2048)]
    # Free fixed-length AR may sample an EOS. The forced-token API
    # forbids it. Keep the shared history up to that decision, then
    # use a fixed corpus tail. Never compare the new tail to free AR.
    for point, slot in ((4, 4), (7, 6)):
        require(reference[point][slot] == 248046, "unexpected EOS position")
        reference[point][slot:] = corpus[point][slot:7]
    require(all(t not in (248044, 248046) for row in reference + corpus for t in row),
            "stop token in forced targets")
    return dict(reference=reference, corpus=corpus)


def header(data):
    lines = ["/* SPDX-License-Identifier: MIT */"]
    for name, length in (("reference", 7), ("corpus", 128)):
        require(len(data[name]) == 9, "frontiers")
        lines.append(f"static const int32_t {name}[POINTS][{length}] = {{")
        for row in data[name]:
            require(len(row) == length and all(type(v) is int and 0 <= v < 248320 for v in row), "IDs")
            lines.append("    {" + ",".join(map(str, row)) + "},")
        lines.append("};")
    return "\n".join(lines)+"\n"


if __name__ == "__main__":
    data = streams(Path(sys.argv[1]))
    Path(sys.argv[2]).write_text(header(data))
    for k, v in data.items():
        print(k, id_hash(sum(v, [])))
