# SPDX-License-Identifier: MIT
"""Check both delay arms against the synthetic duplicate and partial-batch fixture."""
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from primary_hint.service import records, service


def check_arm(arm):
    env = dict(os.environ, G01_VIEW_HOLD=arm, G01_PLE_BATCH_HINT='0')
    result = subprocess.run([sys.argv[1]], capture_output=True, text=True, env=env)
    if result.returncode:
        sys.exit(result.stderr[-800:])
    rows = result.stderr.splitlines()
    (opened, handed), = records(rows, 'G01_VIEW_HOLD')
    cold, = records(rows, 'G01_COLD_PRIMARY')
    ticket = records(rows, 'G01_TICKET')[0]
    if not (0 < opened <= handed <= ticket[4] and cold[-2:] == [90, 0]):
        sys.exit('Unexpected view handoff or residency check')
    if arm == '1' and handed-opened < 10000000:
        sys.exit('Delayed arm returned early')
    prompt = list(range(1027))
    data = service(rows, prompt, False)
    if data['pp']['advised'] or data['tg']['advised']:
        sys.exit('Read advice enabled')
    first = next(i for i, row in enumerate(rows) if row.startswith('G01_READ_SERVICE '))
    for lines, ids in ((rows, prompt[::-1]), (rows[:first]+rows[first+1:], prompt)):
        try:
            service(lines, ids, False)
        except ValueError:
            continue
        sys.exit('Missing or incorrect service record accepted')


for arm in ('0', '1'):
    check_arm(arm)
