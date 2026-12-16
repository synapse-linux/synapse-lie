#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compile the diagnostic alone with a small private file, no GPU or weights."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from generate import generate, HERE
from row_clock.spans import clocks

root = HERE.parents[3]
base = HERE.parent / "row_clock"
source = (base / "fixture.c").read_text()
source = source.replace("    lie_row_reader_options opts;", """
    extern void g01_start(int), g01_finish(void);
    g01_start(fileno(f));
    lie_row_reader_options opts;""")
source = source.replace("    free(ids);", "    free(ids);\n    g01_finish();")
with tempfile.TemporaryDirectory() as work:
    Path(work, 'fixture.c').write_text(source)
    Path(work, 'trial.c').write_text(generate((root / "src/row_reader.c").read_bytes()))
    subprocess.run([os.environ.get("CC", "cc"), "-std=c17", "-Wall", "-Wextra", "-Werror",
                    "-Wpedantic", "-DG01_SMALL_FILE", "-I", root / "include", *sys.argv[1:],
                    "trial.c", "fixture.c", root / "src/weight_decode.c", "-pthread", "-lm",
                    "-o", "fixture"], cwd=work, check=True)
    child = subprocess.run(["./fixture"], capture_output=True, text=True, cwd=work, timeout=30)
    if child.returncode:
        print(child.stderr[-2000:], file=sys.stderr)
        sys.exit(child.returncode)
    lines = child.stderr.splitlines()
    tickets = clocks(lines)
    assert len(tickets) == 129 and tickets[0]["calls"] == 32055
    row, = [json.loads(l.split(" ", 1)[1]) for l in lines if l.startswith("G01_RESIDENCY ")]
    size = (32055 * 320 + 4095) // 4096
    checksum = 14695981039346656037
    for page in range(size):
        checksum = ((checksum ^ page) * 1099511628211) % (1 << 64)
    assert row[2:4] == [size, checksum]
    assert row[4:10] == sorted(row[4:10])
    assert row[10:] == [0] * 7 + [size]
    print(f"PASS {size} distinct pages including final partial page, 129 tickets")
