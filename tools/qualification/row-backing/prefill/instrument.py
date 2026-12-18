#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compile a private C1 comparison against the same pinned reader as the page probe."""
from hashlib import sha256
from pathlib import Path
import sys

PIN = "483c26e008a75c2790a7df91246bd4ddaba9ce26c39dd1bf68aa316800698ff9"


def instrument(raw):
    if sha256(raw).hexdigest() != PIN:
        raise ValueError("review the changed reader first")
    source = raw.decode()

    def change(site, replacement):
        nonlocal source
        if source.count(site) != 1:
            raise ValueError(site)
        source = source.replace(site, replacement)

    boundary = "struct lie_row_reader {"
    change(boundary, Path(__file__).with_name("reuse.inc").read_text() + """
#if LIE_ROW_ASYNC_BATCH_DIAGNOSTIC
#error "Only the synchronous reader is qualified"
#endif
struct lie_row_reader {
    pp_storage pp;""")
    site = "    r->wake_fd = eventfd("
    change(site, """    if (!pp_open(&r->pp, o, r->fd, r->info.direct))
        return failed_creation(r, out, LIE_ROW_IO);
""" + site)
    change("    int code = close_descriptor(&r->fd);", """    int code = pp_close(&r->pp);
    if (code) return close_error(r, code, io_errno);
    code = close_descriptor(&r->fd);""")
    site = "    uint64_t hits, calls, bytes;"
    change(site, site + """
    bool pp;
    uint64_t original, alternate;""")
    change("        read_counts counts = {0};", """        read_counts counts = {
            .pp = q->priority == LIE_ROW_PREFETCH && q->count == 32768
        };""")
    site = "    while (got < needed) {"
    change(site, """    uint64_t file_at = begin;
    int file = pp_select(&r->pp, r->fd, counts->pp, &file_at,
                         &counts->original, &counts->alternate);
    if (file < 0) return errno;
""" + site)
    change("pread(r->fd, buffer + got, bytes - got, (off_t)(begin + got))",
           "pread(file, buffer + got, bytes - got, (off_t)(file_at + got))")
    site = "        r->info.cache_hits += counts.hits;"
    change(site, site + """
        if (r->pp.view) {
            r->pp.original += counts.original;
            r->pp.alternate += counts.alternate;
            if (!counts.pp) r->pp.bypass += counts.calls;
        }""")
    return source


if __name__ == "__main__":
    with Path(sys.argv[2]).open("x") as output:
        output.write(instrument(Path(sys.argv[1]).read_bytes()))
