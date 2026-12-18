# SPDX-License-Identifier: MIT
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from decision import decisions
from walk.timeline import ticket_log


def reject(lines, mode, tickets):
    try:
        decisions(lines,mode,tickets)
    except ValueError:
        return
    raise AssertionError('invalid decisions accepted')


assert __debug__
# Only row 12 crosses a 4 KiB boundary in the 16-row demand.
for mode,masks,switched in [('base','03',0),('probe','03',0),('select','03',16),
                            ('select','00',0),('select','33',0),('select','13',1),
                            ('select','01',15),('select','02',0)]:
    with tempfile.TemporaryDirectory(dir=Path.cwd()) as root:
        run = subprocess.run([sys.argv[1],root],capture_output=True,text=True,
                             env=dict(os.environ,G01_DUAL=mode,G01_MASKS=masks))
    if run.returncode:
        print(run.stderr[-600:])
    run.check_returncode()
    assert run.stdout.strip() == f'{4*(16-switched)} {4*switched}',run.stdout
    lines = run.stderr.splitlines()
    view, jobs = ticket_log(lines)
    assert len(jobs)==5 and jobs[0]['reads']==32768
    tickets = {t['g']:t for t in jobs[1:]}
    for stats in decisions(lines,mode,tickets).values():
        assert stats['issued']==16 and stats['split']==1 and stats['switched']==switched
    line = next(s for s in lines if s.startswith('G01_DUAL [2,0,'))
    reject(lines+[line],mode,tickets)
    reject([s for s in lines if s!=line],mode,tickets)
    reject([line[:-2]+str(1-int(line[-2]))+']' if s==line else s for s in lines],mode,tickets)
    print(mode,masks,switched)
