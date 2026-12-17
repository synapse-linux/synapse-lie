#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compile only the held-out portion of the frozen walk into a private header."""
from pathlib import Path
import sys

from frontiers import SOURCE, digest, read, require


def render(parent):
    require(digest(parent / "plan.json") == SOURCE, "unexpected parent")
    path = parent / "tokens.json"
    require(digest(path) == read(parent / "plan.json")["tokens_sha256"], "physical ID drift")
    tokens = read(path)
    target = tokens[10240:10368]
    require(len(tokens) == 20480 and len(target) == 128 and target[0] == 378 and
            all(type(t) is int and 0 <= t < 248320 for t in target), "wrong continuation")
    return "static const int32_t targets[] = {" + ",".join(map(str, target)) + "};\n"


if __name__ == "__main__":
    sys.stdout.write(render(Path(sys.argv[1])))
