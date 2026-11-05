# SPDX-License-Identifier: MIT
"""Run only the pinned read-only saved-output CPU replay, never a GPU retry."""
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
source = (H / 'replay-saved-view.py').read_bytes()
with (H / 'corrected-saved-CPU-replay.json').open('xb') as output:
    child = subprocess.run(['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o',
        'ConnectTimeout=15', '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157',
        'python3 -B -'], input=source, stdout=output, stderr=subprocess.PIPE, timeout=720)
(H / 'corrected-saved-CPU-replay.stderr').write_bytes(child.stderr)
status = dict(actual_exit_code=child.returncode,
    source_sha256=hashlib.sha256(source).hexdigest(), GPU_work_started=False)
(H / 'corrected-saved-CPU-replay-exit.json').write_text(json.dumps(status, indent=2) + '\n')
print(json.dumps(status))
raise SystemExit(child.returncode)
