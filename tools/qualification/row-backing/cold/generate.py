#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Observe ticket counts and waits on private, initially cold PLE ranges."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from demand.generate import reader as demand_reader
from walk.generate import sub


def reader(raw):
    source = demand_reader(raw)
    site = 'typedef struct {\n    unsigned char *view;'
    source = sub(source, site, (HERE/'private.inc').read_text() + '\n' + site + '\n    cold_pair cold;')
    source = sub(source, '    if (!path) return true;', '    if (!path) return false;')
    site = '    void *view = mmap(NULL, SOURCE_BYTES, PROT_NONE, MAP_PRIVATE, fd, SOURCE_START);'
    source = sub(source, site, '''    if (!cold_start(&p->cold, fd, p->backing.descriptor)) return false;
    void *view = mmap(NULL, SOURCE_BYTES, PROT_NONE, MAP_PRIVATE, p->cold.primary, SOURCE_START);''')
    source = sub(source, '    if (p->backing.reused &&', '''    int cold_error = cold_end(&p->cold);
    if (cold_error) return cold_error;
    if (p->backing.reused &&''')
    source = sub(source, 'return p->backing.descriptor;', 'return p->cold.plain;')
    source = sub(source, 'pp_select(&r->pp, r->fd,', 'pp_select(&r->pp, r->pp.cold.primary,')
    site = '    q->submitted_ns = monotonic_ns();'
    source = sub(source, site, site + '''
    r->pp.cold.count = q->generation;
    if (q->generation <= COLD_MAX)
        r->pp.cold.events[q->generation-1] = (cold_event){
            .rows=q->count, .pp=q->priority == LIE_ROW_PREFETCH, .submit=q->submitted_ns
        };''')
    site = '        r->info.cache_hits += counts.hits;'
    source = sub(source, site, '''        if (q->generation <= COLD_MAX) {
            cold_event *e = &r->pp.cold.events[q->generation-1];
            e->primary += counts.demand || counts.pp ? counts.original : n - counts.hits;
            e->plain += counts.alternate;
            e->calls += counts.calls;
        }
''' + site)
    site = '    while ((q = lookup(r, t)) && q->state != READY && wait)'
    # Capture only the blocking part, from actually waiting under the mutex
    # until the reader marks the ticket ready. A successful poll has no wait.
    source = sub(source, site, '''    uint64_t blocked = 0;
    if (wait && (q = lookup(r, t)) && q->state != READY)
        blocked = monotonic_ns();
''' + site)
    site = '    if (q && q->state == READY) {'
    return sub(source, site, site + '''
        if (q->generation <= COLD_MAX) {
            cold_event *e = &r->pp.cold.events[q->generation-1];
            e->ready = q->ready_ns;
            e->wait = blocked;
            e->collect = monotonic_ns();
        }''')


def fixture():
    source = (HERE.parent/'prefill/fixture.c').read_text()
    source = sub(source, 'n <= 4096+320', 'n == BYTES')
    a = source.index('    const enum probe modes[]')
    b = source.index('    assert(!close(dir)', a)
    return source[:a]+'''    policy = ERROR;
    assert(lie_row_reader_create(&opts, &r) == LIE_ROW_IO && !r);
    policy = SPLIT;
    assert(lie_row_reader_create(&opts, &r) == LIE_ROW_IO && !r);
    policy = REAL;
    for (unsigned trial = 0; trial < 2; ++trial) {
        if (trial) assert(!setenv("G01_DEMAND_MISS", "1", 1));
        assert(lie_row_reader_create(&opts, &r) == LIE_ROW_OK);
        gather(r, output, ids, ROWS, LIE_ROW_PREFETCH);
        gather(r, output, ids, 16, LIE_ROW_DEMAND);
        gather(r, output, ids, 48, LIE_ROW_DEMAND);
        assert(lie_row_reader_close(&r, NULL) == LIE_ROW_OK && !r);
    }
''' + source[b:]


if __name__ == '__main__':
    out = Path(sys.argv[1])
    (out/'trial-reader.c').write_text(reader((HERE.parents[3]/'src/row_reader.c').read_bytes()))
    (out/'fixture.c').write_text(fixture())
