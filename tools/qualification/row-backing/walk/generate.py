#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compose the pinned PLE reader and existing page probe for a four-point walk."""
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


def reader(raw):
    base = instrument(raw)
    pages = (PROBES/"row_pages/pages.inc").read_text()
    pages = sub(pages, "PAGE_TICKETS = 129", "PAGE_TICKETS = 516")
    pages = sub(pages, "    if (!view || q->generation", """    if (q->count == 32768) return;
    if (!view || q->generation""")
    pages = sub(pages, "if (b->generation == 1)", "if (tickets[b->generation-1].rows == 32768)")
    pages = sub(pages, "        const page_ticket *t = page_log + k;",
                "        if (tickets[k].rows == 32768) continue;\n        const page_ticket *t = page_log + k;")
    detail = sub((HERE/"walk.inc").read_text(), "/* Insert private page sampler. */", pages)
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


def fixture():
    source = (PROBES/"row_clock/fixture.c").read_text()
    source = sub(source, "k <= CALLS", "k < 4*(CALLS+1)")
    source = sub(source, "k == 0 ? PROMPT : 16", "k % (CALLS+1) == 0 ? PROMPT : 16")
    return sub(source, "LIE_ROW_DEMAND,", "rows == PROMPT ? LIE_ROW_PREFETCH : LIE_ROW_DEMAND,")


def owner():
    source = (PROBES/"seed_peers/decode-waits.c").read_text()
    source = sub(source, "samples[128]", "samples[512]")
    start = source.index("TRACE_HIP(hipGraphLaunch,")
    end = source.index("TRACE_HIP(hipMemcpyAsync,",start)
    return source[:start]+source[end:]+"\n"+(HERE/"owner.inc").read_text()


if __name__ == "__main__":
    target = Path(sys.argv[1])
    for name, value in (("reader.c", reader((HERE.parents[3]/"src/row_reader.c").read_bytes())),
                        ("fixture.c", fixture()), ("owner.c", owner())):
        (target/name).write_text(value)
