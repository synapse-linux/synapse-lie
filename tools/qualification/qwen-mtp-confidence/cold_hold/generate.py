#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Delay handoff of the private, still-unread PLE view in a test-only reader."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from primary_hint.generate import generate as observed


def generate(raw):
    source = observed(raw)
    # Keep the original full-range mincore check *after* the delay.
    anchor = '    void *view = mmap(NULL, SOURCE_BYTES, PROT_NONE, MAP_PRIVATE, fd, start);'
    function = 'static int cold_view(int source, uint64_t start, uint64_t *inode) {'
    if source.count(anchor) != 1 or source.count(function) != 1:
        raise ValueError('review cold mapping')
    source = source.replace(function, '#include <inttypes.h>\nstatic uint64_t monotonic_ns(void);\n' + function)
    return source.replace(anchor, r'''    const char *arm = getenv("G01_VIEW_HOLD");
    if (!arm || (strcmp(arm, "0") && strcmp(arm, "1"))) goto fail;
    const uint64_t opened = monotonic_ns();
    if (!opened) goto fail;
    if (*arm == '1') {
#ifdef G01_SMALL_FIXTURE
        const uint64_t delay = UINT64_C(10000000);
#else
        const uint64_t delay = UINT64_C(37000000000);
#endif
        const uint64_t until = opened + delay;
        struct timespec deadline = {(time_t)(until / 1000000000), (long)(until % 1000000000)};
        int rc;
        do {
            rc = clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &deadline, NULL);
        } while (rc == EINTR);
        if (rc) goto fail;
    }
    const uint64_t handed = monotonic_ns();
    if (handed < opened) goto fail;
    fprintf(stderr, "G01_VIEW_HOLD [%" PRIu64 ",%" PRIu64 "]\n", opened, handed);
''' + anchor)


if __name__ == '__main__':
    source = generate(Path(sys.argv[1]).read_bytes())
    with Path(sys.argv[2]).open('x') as out:
        out.write(source)
