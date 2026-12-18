#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate a private observer for the unmodified buffered C8 row reader."""
from hashlib import sha256
from pathlib import Path
import sys

from generate import sub

HERE = Path(__file__).resolve().parent
READER = "483c26e008a75c2790a7df91246bd4ddaba9ce26c39dd1bf68aa316800698ff9"


def instrument(raw):
    if sha256(raw).hexdigest() != READER:
        raise ValueError("review the changed row reader before instrumentation")
    survey = (HERE/"survey.inc").read_text()
    survey = sub(survey, "r->pp.view || ", "")
    survey = sub(survey, "q->generation-1", "q->tag-1")
    survey = sub(survey, "i < ticket_count", "i < PAGE_TICKETS")
    survey = sub(survey, "            s->pages++;", """            if (!(bit & 1u))
                observations[q->tag-1].missing[s->pages/4] |= 1u << (s->pages%4);
            s->pages++;""")
    probe = sub((HERE/"c8_survey.inc").read_text(), "/* Insert the existing sorted-page survey. */", survey)
    site = "static void *run(void *context) {"
    code = sub(raw.decode(), site, probe+"\n"+site)
    code = sub(code, "        q->next += n;", """        const size_t first = q->next;
        q->next += n;""")
    code = sub(code, "        read_counts counts = {0};", """        unsigned hits = 0;
        const long before = q->count == GATHER_ROWS ? worker_blocks() : -1;
        read_counts counts = {0};""")
    code = sub(code, "            int rc = read_one(", """            const uint64_t previous_hits = counts.hits;
            int rc = read_one(""")
    code = sub(code, "            if (rc && !error)", """            if (counts.hits > previous_hits) hits |= 1u << i;
            if (rc && !error)""")
    site = "        pthread_mutex_lock(&r->mutex);\n        r->info.cache_hits += counts.hits;"
    code = sub(code, site, """        const long after = before >= 0 ? worker_blocks() : -1;
        pthread_mutex_lock(&r->mutex);
        if (before >= 0) c8_batch(q, first, n, hits, counts, before, after);
        r->info.cache_hits += counts.hits;""")
    site = "    q->submitted_ns = monotonic_ns();"
    code = sub(code, site, site+"\n    c8_submit(r, q);")
    return sub(code, "    free(r->workers);", "    c8_retire(r);\n    free(r->workers);")


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x") as output:
        output.write(instrument((HERE.parents[3]/"src/row_reader.c").read_bytes()))
