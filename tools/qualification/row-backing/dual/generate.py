#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Derive the isolated dual-source experiment from the pinned reader walk."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from walk.generate import reader, owner, sub


def build(raw):
    base = reader(raw)
    site = 'static void pages_submit('
    base = sub(base,site,(HERE/'dual.inc').read_text()+'\n'+site)
    site = '        if (view == MAP_FAILED || !view) abort();'
    base = sub(base,site,site+'\n        dual_init(r);')
    site = '    if (!view || q->generation > PAGE_TICKETS'
    base = sub(base,site,'    if (q->priority != LIE_ROW_DEMAND || q->count != 16) abort();\n'+site)
    site = '    s->before = pages_mask(s->offset);'
    base = sub(base,site,site+'\n    dual_check(b,s);')
    site = '    ssize_t n = pread(fd, target, size, offset);'
    base = sub(base,site,"""    if (decisions[claim.generation-1][claim.first].selected) {
        fd = plain_fd;
        offset -= (off_t)origin;
    }
"""+site)
    return sub(base,'    pages_retire(r);','    dual_retire();\n    pages_retire(r);')


def fixture():
    # Keep the byte oracle and sealed backing setup shared with the PP test.
    raw = (HERE.parent/'prefill/fixture.c').read_text()
    start = raw.index('enum probe')
    end = raw.index('static uint16_t pattern')
    raw = raw[:start] + (HERE/'masks.inc').read_text() + '\n' + raw[end:]
    start = raw.index('    if (policy == ERROR)')
    raw = raw[:start] + raw[raw.index('    assert(done.status == LIE_ROW_OK',start):]
    start = raw.index('    const enum probe modes')
    end = raw.index('    assert(!close(dir)',start)
    return raw[:start]+"""    assert(lie_row_reader_create(&opts, &r) == LIE_ROW_OK);
    gather(r, output, ids, ROWS, LIE_ROW_PREFETCH);
    for (unsigned i=0; i<16; ++i) ids[i] = i;
    audit = true;
    for (unsigned j=0; j<4; ++j) gather(r, output, ids, 16, LIE_ROW_DEMAND);
    assert(lie_row_reader_close(&r,NULL) == LIE_ROW_OK && !r);
    printf("%u %u\\n", primary_reads, other_reads);
""" + raw[end:]


if __name__ == '__main__':
    out = Path(sys.argv[1])
    (out/'reader.c').write_text(build((HERE.parents[3]/'src/row_reader.c').read_bytes()))
    (out/'owner.c').write_text(owner())
    (out/'fixture.c').write_text(fixture())
