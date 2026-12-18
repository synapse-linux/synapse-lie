# SPDX-License-Identifier: MIT
"""Reconstruct the physical C1 chunk page sets from the qualified n-gram vectors."""
import hashlib
from pathlib import Path
import re
import struct

from replay import check, read, sha
from primary_hint.service import signature

ROOT = Path(__file__).resolve().parents[4]
PAGE, STRIDE, CHUNK = 4096, 320, 2048
FIRST = "f6f7c2bba9d4c87bb9001fc06a248242d0f2fa2e9694351939cd333d42b7c36c"
MASK = (1 << 64) - 1


def vectors():
    header = (ROOT / "tests/ngram_golden.h").read_text()
    values = {}
    for key, n in (("multipliers", 3), ("sizes", 16), ("offsets", 16)):
        line, = [line for line in header.splitlines() if f"golden_{key}[]" in line]
        values[key] = [int(x) for x in re.findall(r"UINT64_C\((\d+)\)", line)]
        check(len(values[key]) == n and all(0 <= v <= MASK for v in values[key]), "index vectors")
    return values


def windows(tokens, vec):
    """Reuse only prior physical prompt history, never a discarded continuation."""
    eos = 248044
    older = last = eos
    check(tokens and len(tokens) % CHUNK == 0, "partial token chunk")
    for start in range(0, len(tokens), CHUNK):
        rows = set()
        for token in tokens[start:start+CHUNK]:
            check(type(token) is int and 0 <= token < 248320, "token range")
            mixed = token * vec["multipliers"][0] & MASK
            for index, past in enumerate((last, older if last != eos else eos)):
                mixed ^= past * vec["multipliers"][index+1] & MASK
                for h in range(8*index, 8*index+8):
                    rows.add(mixed % vec["sizes"][h] + vec["offsets"][h])
            older, last = last, token
        yield rows


def pages(rows):
    return {p for row in rows for p in (row*STRIDE//PAGE, (row*STRIDE+STRIDE-1)//PAGE)}


def digest(items):
    return hashlib.sha256(b"".join(struct.pack("<I", i) for i in sorted(items))).hexdigest()


def geometry(tokens, first):
    check(sha(first) == FIRST, "unverified prompt rows")
    prior = set()
    prior_ids = set()
    layouts = []
    targets = []
    for i, ids in enumerate(windows(tokens, vectors())):
        if not i:
            check(sorted(ids) == read(first)["pp"], "first sorted row list")
        wanted = pages(ids)
        targets.append(wanted)
        layouts.append(dict(depth=(i+1)*CHUNK, jobs=len(ids), pages=len(wanted),
                            signature=signature(sorted(wanted)), row_sha256=digest(ids),
                            page_sha256=digest(wanted), earlier_pages=len(wanted & prior),
                            earlier_rows=len(ids & prior_ids)))
        prior.update(wanted)
        prior_ids.update(ids)
    return layouts, targets
