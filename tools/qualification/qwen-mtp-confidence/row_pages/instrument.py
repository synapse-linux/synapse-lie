#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Observe the BF16 decode reads in a separate, pinned C1 benchmark build."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parent))
from row_clock.instrument import instrument


def page_reader(raw):
    source = instrument(raw)

    def insert(site, extra, before=False):
        nonlocal source
        if source.count(site) != 1:
            raise ValueError(site)
        source = source.replace(site, extra+"\n"+site if before else site+"\n"+extra)

    insert("static ssize_t timed_pread(", (HERE/"pages.inc").read_text(), True)
    insert("    clock_submit(r, q);", "    pages_submit(r, q);")
    insert("    uint64_t first = monotonic_ns();",
           "    page_sample *sample = pages_before(b, size, offset);", True)
    insert("    uint64_t elapsed = monotonic_ns() - first;",
           "    if (sample) pages_after(sample, first, elapsed, n);")
    insert("    free(r->workers);", "    pages_retire(r);", True)
    return source


if __name__ == "__main__":
    with Path(sys.argv[2]).open("x") as output:
        output.write(page_reader(Path(sys.argv[1]).read_bytes()))
