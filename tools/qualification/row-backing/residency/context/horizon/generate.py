#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Derive one alternative resource owner without modifying the sealed overlay."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
from generate import owner, sub


def produce(out):
    out.mkdir(exist_ok=True, parents=True)
    (out/"owner.inc").write_text(sub(owner(), "size_t segments,", "size_t stride, segments,"))
    context = sub((BASE/"context.c").read_text(), '#include "context.h"', '#include "hint.h"')
    context = sub(context, "    if (r->high_water ||", """    size_t stride = g01_acquiring_rows();
    if ((stride != G01_FIRST_ROWS && stride != 2*G01_FIRST_ROWS) ||
        (r->stride && stride != r->stride) || r->high_water ||""")
    context = sub(context, "row_bytes * G01_FIRST_ROWS", "row_bytes * stride", 2)
    context = sub(context, "r->segments = 1;", "r->stride = stride;\n            r->segments = 1;")
    context = sub(context, "G01_GUARD + G01_FIRST_ROWS - 1) / G01_FIRST_ROWS",
                  "G01_GUARD + r->stride - 1) / r->stride")
    (out/"sized.c").write_text(context)
    # Exercise the original failure sweep at both strides. Keep the same
    # capacity and guard, including the last partial segment.
    fixture = (BASE/"fixture.c").read_text()
    fixture = sub(fixture, '#include "context.h"', '''#include "hint.h"
enum { ROWS = G01_FIRST_ROWS * SCALE, LIMIT = ROWS - G01_GUARD,
       SEGMENTS = (G01_CAPACITY + G01_GUARD + ROWS-1)/ROWS };
static size_t creating;
size_t g01_acquiring_rows(void) { return creating; }''')
    a, b = fixture.split("static void *wrong_owner")
    b = sub(b, "G01_FIRST_ROWS", "ROWS", 3)
    b = sub(b, "G01_LIMIT", "LIMIT", 3)
    b = sub(b, "G01_SEGMENTS", "SEGMENTS", 2)
    b = sub(b, "inject = fault;", "inject = fault;\n    creating = ROWS;")
    b = sub(b, "    unsigned char *old = k;", "    creating = 0;\n    unsigned char *old = k;")
    (out/"sized_fixture.c").write_text(a+"static void *wrong_owner"+b)


if __name__ == "__main__":
    produce(Path(sys.argv[1]))
