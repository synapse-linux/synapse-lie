# SPDX-License-Identifier: MIT
"""Collect only the terminated own window, then replay the unchanged reviewer."""
import json
from pathlib import Path
import subprocess
import sys

H=Path(__file__).resolve().parent
driver=json.loads((H/'actual-window-driver-result.json').read_text())
assert not driver['timeout']and driver['error']is None
steps=[]
for name in ['collect.py','replay.py']:
    with(H/(name+'.post.log')).open('xb')as out:
        code=subprocess.run([sys.executable,'-B',str(H/name)],stdout=out,
            stderr=subprocess.STDOUT,timeout=900).returncode
    steps.append(dict(script=name,actual_exit_code=code))
    (H/'collection-replay-exits.json').write_text(json.dumps(steps,indent=2)+'\n')
    print(json.dumps(steps[-1]),flush=True)
    if code:raise SystemExit(code)
