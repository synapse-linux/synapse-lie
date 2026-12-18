# SPDX-License-Identifier: MIT
"""Exercise consecutive prefix surveys on the private CPU fixture."""
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'walk'))
from timeline import records, ticket_log
from analyze import survey

assert __debug__
run = subprocess.run([sys.argv[1]], capture_output=True, check=True, text=True, timeout=30)
lines = run.stderr.splitlines()
n = int(sys.argv[2]) if len(sys.argv) > 2 else 4
_, tickets = ticket_log(lines, frontiers=n)
assert len(tickets) == n*129
prompts = tickets[::129]
points = survey(lines, prompts, frontiers=n)
pages = (32055*320+4095)//4096
signature = 14695981039346656037
for page in range(pages):
    signature = ((signature ^ page)*1099511628211) % (1 << 64)
for item in points:
    assert item['pages'] == pages and item['signature'] == signature
    assert item['jobs'] == item['reads'] == 32055
    assert item['missing'] == 0 and item['survey_ns'] > 0
rows = list(records(lines, 'G01_PREFILL_PAGES', 8))
for i, value in [(0,2), (1,0), (2,prompts[1]['collected']+1), (4,pages+1), (7,0)]:
    altered = [r.copy() for r in rows]
    altered[1][i] = value
    try:
        survey(['G01_PREFILL_PAGES '+json.dumps(r) for r in altered], prompts, frontiers=n)
    except ValueError:
        continue
    raise AssertionError(i)
print(f'CPU survey passed over {n} frontiers and {len(tickets)} tickets')
