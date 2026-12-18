# SPDX-License-Identifier: MIT
"""Two anonymous cold ranges. Exercise control, trial and refused probes."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

with tempfile.TemporaryDirectory(dir=Path.cwd()) as root:
    run = subprocess.run([sys.argv[1], root], capture_output=True, text=True)
    print(run.stdout, run.stderr)
    run.check_returncode()

    def records(key):
        return [json.loads(v.split(' ', 1)[1]) for v in run.stderr.splitlines()
                if v.startswith(key + ' ')]

    empty = records('G01_EMPTY')
    if len(empty) != 2 or any(a == b or pages != 2560 for a,b,pages in empty):
        raise ValueError('initial residency')
    events = records('G01_COLD')
    if len(events) != 6:
        raise ValueError('tickets')
    for index, row in enumerate(events):
        i, count, pp, primary, plain, calls, submit, ready, wait, collect = row
        if not (i == index%3+1 and count == (32768,16,48)[i-1] and pp == (i == 1)
                and primary+plain == count == calls and 0 < submit <= ready <= collect
                and (wait == 0 or submit <= wait <= ready)):
            raise ValueError(row)
        if plain != (count if pp or index >= 3 else 0):
            raise ValueError('source routing')
