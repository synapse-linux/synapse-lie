# SPDX-License-Identifier: MIT
"""One bounded synthetic comparator; preserve failure and timeout separately."""
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(sys.argv[1])
assert sys.argv[2:] == ['0']
plan = json.loads((root / 'plan.json').read_text())
assert plan['cases'] == ['fixture'] and plan['case_seconds'] == {'fixture': 180}
env = {key: value for key, value in os.environ.items() if not key.startswith('LIE_DIAG_')}
with (root / 'fixture.jsonl').open('xb') as output, (root / 'fixture.stderr').open('xb') as error:
    child = subprocess.Popen([str(root / 'fixture'), '--qualify', str(root / 'arrays.bin.gz')],
                             env=env, stdout=output, stderr=error)
    timed_out = False
    try:
        child.wait(timeout=170)
    except subprocess.TimeoutExpired:
        timed_out = True
        child.terminate()
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait(timeout=5)
(root / 'fixture-exit.json').write_text(json.dumps(dict(actual_exit_code=child.returncode,
                                                     timed_out=timed_out)) + '\n')
raise SystemExit(124 if timed_out else child.returncode)
