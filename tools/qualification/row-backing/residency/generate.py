#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate matching private survey, CPU fixture and decode observer sources."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from walk import generate as walk
from walk.generate import sub


def reader(raw, frontiers=4):
    source = walk.reader(raw, frontiers)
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--bundle-frontiers', type=int, choices=(4, 10))
    args = parser.parse_args()
    raw = (HERE.parents[3]/'src/row_reader.c').read_bytes()
    if args.bundle_frontiers:
        n = args.bundle_frontiers
        args.out.mkdir(exist_ok=True, parents=True)
        for name, source in [('survey', reader(raw, n)), ('fixture', walk.fixture(n)), ('owner', walk.owner(n))]:
            (args.out/(name+'.c')).write_text(source)
    else:
        args.out.write_text(reader(raw))
