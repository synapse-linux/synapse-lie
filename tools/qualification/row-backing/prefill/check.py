# SPDX-License-Identifier: MIT
import json
from pathlib import Path
import subprocess
import sys
import tempfile

with tempfile.TemporaryDirectory(dir=Path.cwd()) as root:
    run = subprocess.run([sys.argv[1], root], text=True, capture_output=True)
    print(run.stdout, run.stderr)
    run.check_returncode()
    counters = [json.loads(s.split(' ', 1)[1]) for s in run.stderr.splitlines()
                if s.startswith('G01_PP_STORAGE ')]
    if (len(counters) != 5 or any(hits+misses != 32768 or direct
                                  for hits, misses, direct in counters[:2]) or
            counters[2:] != [[30720, 2048, 32832], [0, 32768, 32832], [0, 0, 0]]):
        raise ValueError(counters)
