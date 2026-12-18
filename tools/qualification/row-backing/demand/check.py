# SPDX-License-Identifier: MIT
import json
from pathlib import Path
import subprocess
import sys
import tempfile

with tempfile.TemporaryDirectory(dir=Path.cwd()) as root:
    run = subprocess.run([sys.argv[1],root],capture_output=True,text=True)
    print(run.stdout,run.stderr)
    run.check_returncode()
    def values(tag):
        return [json.loads(v.split(' ',1)[1]) for v in run.stderr.splitlines() if v.startswith(tag+' ')]
    pp = values('G01_PP_STORAGE')
    tg = values('G01_DEMAND')
    if len(pp)!=8 or pp[2:5]!=[[30720,2048,32832],[0,32768,32832],[0,0,0]]:
        raise ValueError(pp)
    if tg != [[0,0]]*5 + [[60,4],[0,64],[0,0]]:
        raise ValueError(tg)
    if pp[-3:] != [[0,0,178],[0,0,178],[0,0,0]]:
        raise ValueError('demand retry accounting')
