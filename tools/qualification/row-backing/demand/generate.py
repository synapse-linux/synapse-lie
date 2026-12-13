#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Same private split prefill in both arms. One extra residency check on demand."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from prefill.instrument import instrument
from walk.generate import sub


def reader(raw):
    source = instrument(raw)
    source = sub(source,'    uint64_t original, alternate, bypass;',
                 '''    uint64_t original, alternate, bypass, direct, fallback;
    bool demand;''')
    source = sub(source,'    if (!path) return true;', '''    const char *mode = getenv("G01_DEMAND_MISS");
    if (mode && (strcmp(mode,"1") || !path)) return false;
    p->demand = mode != NULL;
    if (!path) return true;''')
    source = sub(source,'    bool pp;', '    bool pp, demand;')
    source = sub(source,'            .pp = q->priority', '''            .demand = r->pp.demand && q->priority == LIE_ROW_DEMAND && q->count <= 48,
            .pp = q->priority''')
    source = sub(source,'r->fd, counts->pp, &file_at,',
                 'r->fd, counts->pp || counts->demand, &file_at,')
    source = sub(source,'''            r->pp.original += counts.original;
            r->pp.alternate += counts.alternate;''','''            if (counts.demand) {
                r->pp.direct += counts.original;
                r->pp.fallback += counts.alternate;
            } else {
                r->pp.original += counts.original;
                r->pp.alternate += counts.alternate;
            }''')
    return sub(source,'                p->original, p->alternate, p->bypass);',
               '''                p->original, p->alternate, p->bypass);
        fprintf(stderr, "G01_DEMAND [%" PRIu64 ",%" PRIu64 "]\\n",
                p->direct, p->fallback);''')


def fixture():
    source = (HERE.parent/'prefill/fixture.c').read_text()
    source = sub(source,'    const enum probe modes[]', '''    assert(!unsetenv(key));
    assert(!setenv("G01_DEMAND_MISS", "1", 1));
    assert(lie_row_reader_create(&opts, &r) == LIE_ROW_IO && !r);
    assert(!setenv(key, argv[1], 1));
    assert(!setenv("G01_DEMAND_MISS", "wrong", 1));
    assert(lie_row_reader_create(&opts, &r) == LIE_ROW_IO && !r);
    assert(!unsetenv("G01_DEMAND_MISS"));
    const enum probe modes[]''')
    # Preserve the existing split prefill oracle verbatim, then exercise the
    # new effective flag. Demand failures must propagate through the ticket.
    site = '    assert(!close(dir) && !close(fd));'
    return sub(source,site,'''    assert(!setenv("G01_DEMAND_MISS", "1", 1));
    for (policy = SPLIT; policy <= ERROR; ++policy) {
        assert(lie_row_reader_create(&opts, &r) == LIE_ROW_OK);
        attempts = 0;
        primary_reads = 0;
        other_reads = 0;
        audit = true;
        for (unsigned j = 0; j < 48; ++j) ids[j] = j;
        gather(r, output, ids, 16, LIE_ROW_DEMAND);
        gather(r, output, ids, 48, LIE_ROW_DEMAND);
        if (policy != ERROR) {
            unsigned misses = policy == SPLIT ? 4 : 64;
            assert(primary_reads == 64-misses && other_reads == misses+1);
            gather(r, output, ids, 48, LIE_ROW_PREFETCH);
            for (unsigned j = 0; j < 64; ++j) ids[j] = j;
            gather(r, output, ids, 64, LIE_ROW_DEMAND);
            assert(primary_reads == 64-misses+112 && other_reads == misses+1);
        }
        assert(lie_row_reader_close(&r, NULL) == LIE_ROW_OK && !r);
        audit = false;
    }
''' + site)


if __name__ == '__main__':
    out = Path(sys.argv[1])
    (out/'trial-reader.c').write_text(reader((HERE.parents[3]/'src/row_reader.c').read_bytes()))
    (out/'fixture.c').write_text(fixture())
