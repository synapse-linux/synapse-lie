#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Insert bounded intra-batch advice and per-thread accounting in a private reader."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from primary_cold.generate import generate as cold


def generate(raw):
    source = cold(raw)

    def replace(site, text):
        nonlocal source
        if source.count(site) != 1:
            raise ValueError(site)
        source = source.replace(site, text)

    replace('    bool closing, mutex_ready, wake_ready, done_ready;',
            '    bool advise_batch;\n    bool closing, mutex_ready, wake_ready, done_ready;')
    replace('    r->options = *o;', r'''    r->options = *o;
    const char *hint = getenv("G01_PLE_BATCH_HINT");
    if (!hint || (strcmp(hint, "0") && strcmp(hint, "1"))) abort();
    r->advise_batch = !strcmp(hint, "1");''')
    replace('static void clock_report(void) {', (HERE/'observe.inc').read_text() +
            '\nstatic void clock_report(void) {\n    service_report();')
    replace('        current_batch->start = monotonic_ns();', '''        struct rusage before;
        if (getrusage(RUSAGE_THREAD, &before)) abort();
        current_batch->start = monotonic_ns();
        service_begin(r, jobs, n);''')
    replace('        current_batch->end = monotonic_ns();', '''        current_batch->end = monotonic_ns();
        service_end(&before);''')
    # The fixture has 1,152 rows, an integral number of pages, and two tickets.
    replace('#define SOURCE_BYTES UINT64_C(40960)', '#define SOURCE_BYTES UINT64_C(368640)')
    return source


if __name__ == '__main__':
    source = generate(Path(sys.argv[1]).read_bytes())
    with Path(sys.argv[2]).open('x') as out:
        out.write(source)
