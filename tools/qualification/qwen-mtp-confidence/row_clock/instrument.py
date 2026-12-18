#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Insert clock observations in a private C1 diagnostic translation unit."""
import hashlib
from pathlib import Path
import sys

PIN = "483c26e008a75c2790a7df91246bd4ddaba9ce26c39dd1bf68aa316800698ff9"
HERE = Path(__file__).resolve().parent


def instrument(raw):
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("review clock sites for the new reader first")
    source = raw.decode()

    def replace(site, text):
        nonlocal source
        if source.count(site) != 1:
            raise ValueError(site)
        source = source.replace(site, text)

    def after(site, extra):
        replace(site, site+"\n"+extra)

    boundary = "void lie_row_reader_options_init("
    replace(boundary, (HERE/"clock.inc").read_text()+"\n"+boundary)
    after("    q->submitted_ns = monotonic_ns();", "    clock_submit(r, q);")
    after("        q->next += n;", "        clock_claim(r, q, w, n);")
    replace("        int error = 0;\n        read_counts counts",
            "        current_batch->start = monotonic_ns();\n        int error = 0;\n        read_counts counts")
    replace("ssize_t n = pread(r->fd,", "ssize_t n = timed_pread(r->fd,")
    lock = "        pthread_mutex_lock(&r->mutex);\n        r->info.cache_hits += counts.hits;"
    replace(lock, """        current_batch->end = monotonic_ns();
        pthread_mutex_lock(&r->mutex);
        current_batch->returned = monotonic_ns();
        current_batch = NULL;
        r->info.cache_hits += counts.hits;""")
    after("    q->state = FINALIZING;", """    clock_ticket *mark = &tickets[q->generation-1];
    mark->finalize = monotonic_ns();""")
    replace("    if (copy)\n        for", "    mark->begin_copy = monotonic_ns();\n    if (copy)\n        for")
    replace("    pthread_mutex_lock(&r->mutex);\n    q->ready_ns = monotonic_ns();",
            """    mark->end_copy = monotonic_ns();
    pthread_mutex_lock(&r->mutex);
    q->ready_ns = monotonic_ns();
    mark->ready = q->ready_ns;""")
    after("    if (q && q->state == READY) {", "        tickets[q->generation-1].collected = monotonic_ns();")
    return source


if __name__ == "__main__":
    with Path(sys.argv[2]).open("x") as output:
        output.write(instrument(Path(sys.argv[1]).read_bytes()))
