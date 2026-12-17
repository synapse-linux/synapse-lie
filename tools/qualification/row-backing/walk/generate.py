#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compose the pinned PLE reader and existing page probe for one bounded C1 walk."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PROBES = HERE.parents[1] / "qwen-mtp-confidence"
sys.path.insert(0, str(HERE.parent))
from prefill.instrument import instrument


def sub(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"review insertion site {before}")
    return text.replace(before, after)


def capacity(frontiers):
    if frontiers not in (4, 10):
        raise ValueError("unqualified walk length")
    # One PP ticket plus at most one ticket per generated token.
    return frontiers * 129, frontiers * 128


def reader(raw, frontiers=4):
    tickets, _ = capacity(frontiers)
    base = instrument(raw)
    pages = (PROBES/"row_pages/pages.inc").read_text()
    pages = sub(pages, "PAGE_TICKETS = 129", f"PAGE_TICKETS = {tickets}")
    pages = sub(pages, "    if (!view || q->generation", """    if (q->count == 32768) return;
    if (!view || q->generation""")
    pages = sub(pages, "if (b->generation == 1)", "if (tickets[b->generation-1].rows == 32768)")
    pages = sub(pages, "        const page_ticket *t = page_log + k;",
                "        if (tickets[k].rows == 32768) continue;\n        const page_ticket *t = page_log + k;")
    detail = sub((HERE/"walk.inc").read_text(), "/* Insert private page sampler. */", pages)
    detail = sub(detail, "tickets[516]", f"tickets[{tickets}]")
    if frontiers != 4:
        detail = sub(detail, "four 2K increments and at most 4 x 128",
                     f"{frontiers} 2K increments and at most {frontiers} x 128")
    site = "void lie_row_reader_options_init("
    base = sub(base, site, detail+"\n"+site)
    site = "    q->submitted_ns = monotonic_ns();"
    base = sub(base, site, site+"\n    walk_submit(r, q);")
    site = "        q->next += n;"
    base = sub(base, site, site+"""
        claim = (clock_batch){.generation=q->generation, .first=q->next-n, .n=n};""")
    base = sub(base, "ssize_t n = pread(file,", "ssize_t n = walk_read(file,")
    site = "        r->info.cache_hits += counts.hits;"
    base = sub(base, site, """        walk_ticket *mark = &tickets[q->generation-1];
        mark->calls += counts.calls;
        mark->alternate += counts.alternate;
        mark->primary += counts.original;
""" + site)
    site = "    q->ready_ns = monotonic_ns();"
    base = sub(base, site, site+"\n    tickets[q->generation-1].ready = q->ready_ns;")
    site = "    if (q && q->state == READY) {"
    base = sub(base, site, site+"\n        tickets[q->generation-1].collected = monotonic_ns();")
    base = sub(base, "    return collect(r, t, out, true);", """    uint64_t start = monotonic_ns();
    lie_row_status rc = collect(r, t, out, true);
    if (rc == LIE_ROW_OK) {
        walk_ticket *mark = &tickets[t.generation-1];
        mark->wait_start = start;
        mark->wait_end = monotonic_ns();
    }
    return rc;""")
    return sub(base, "    free(r->workers);", "    walk_retire(r);\n    free(r->workers);")


def fixture(frontiers=4):
    capacity(frontiers)
    source = (PROBES/"row_clock/fixture.c").read_text()
    source = sub(source, "k <= CALLS", f"k < {frontiers}*(CALLS+1)")
    source = sub(source, "k == 0 ? PROMPT : 16", "k % (CALLS+1) == 0 ? PROMPT : 16")
    return sub(source, "LIE_ROW_DEMAND,", "rows == PROMPT ? LIE_ROW_PREFETCH : LIE_ROW_DEMAND,")


def owner(frontiers=4):
    _, calls = capacity(frontiers)
    source = (PROBES/"seed_peers/decode-waits.c").read_text()
    source = sub(source, "samples[128]", f"samples[{calls}]")
    start = source.index("TRACE_HIP(hipGraphLaunch,")
    end = source.index("TRACE_HIP(hipMemcpyAsync,",start)
    extra = sub((HERE/"owner.inc").read_text(), "executions[512]", f"executions[{calls}]")
    return source[:start]+source[end:]+"\n"+extra


if __name__ == "__main__":
    target = Path(sys.argv[1])
    for name, value in (("reader.c", reader((HERE.parents[3]/"src/row_reader.c").read_bytes())),
                        ("fixture.c", fixture()), ("owner.c", owner())):
        (target/name).write_text(value)
