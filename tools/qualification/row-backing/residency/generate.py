#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Extend the pinned four-increment observer in a private host translation unit."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from walk import generate as walk
from walk.generate import sub


def reader(raw):
    source = walk.reader(raw)
    site = 'static void walk_submit('
    source = sub(source, site, (HERE/'survey.inc').read_text()+'\n'+site)
    source = sub(source, '    pages_submit(r, q);',
                 '    pages_submit(r, q);\n    survey_submit(r, q);')
    source = sub(source, '    pages_retire(r);', '    survey_retire();\n    pages_retire(r);')
    source = sub(source, '        int error = 0;\n        read_counts counts', '''        const long before = q->count == 32768 ? worker_blocks() : -1;
        int error = 0;
        read_counts counts''')
    source = sub(source, '        pthread_mutex_lock(&r->mutex);\n        walk_ticket *mark',
                 '''        const long after = before >= 0 ? worker_blocks() : -1;
        pthread_mutex_lock(&r->mutex);
        if (before >= 0) {
            if (after < before) abort();
            surveys[q->generation-1].blocks += (uint64_t)(after-before);
            surveys[q->generation-1].batches++;
        }
        walk_ticket *mark''')
    return source


if __name__ == '__main__':
    out = Path(sys.argv[1])
    raw = (HERE.parents[3]/'src/row_reader.c').read_bytes()
    out.write_text(reader(raw))
