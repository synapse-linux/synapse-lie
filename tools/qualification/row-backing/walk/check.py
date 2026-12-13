# SPDX-License-Identifier: MIT
from pathlib import Path
import json
import subprocess
import sys
from timeline import ticket_log, merged_ns, timeline


def reject(fn, message):
    try:
        fn()
    except ValueError as exc:
        assert message in str(exc), exc
    else:
        raise AssertionError(message)


assert __debug__
assert merged_ns([(90,110),(50,100),(30,45),(55,68),(12,4)]) == 75
record = subprocess.run([sys.argv[1]], capture_output=True, text=True, check=True)
lines = record.stderr.splitlines()
view, tickets = ticket_log(lines)
assert len(tickets) == 516 and sum(t['jobs'] for t in tickets) == 4*(32055+128*16)
for i,t in enumerate(tickets):
    assert t['rows'] == (16 if i%129 else 32768)
    assert t['exposed'] <= t['wait']
missing = next(v for v in lines if v.startswith('G01_READ [260,0,'))
reject(lambda: ticket_log([v for v in lines if v!=missing]), 'missing physical read')
reject(lambda: ticket_log(lines+[missing]), 'missing physical read')
reject(lambda: ticket_log([v for v in lines if not v.startswith('G01_WALK [260,')]), 'ticket times')
jobs=[]
for step in range(4):
    total = 0
    for j in range(128):
        ordinal=128*step+j
        t=tickets[step*129+j+1]
        ns=t['end']-t['submit']
        total += ns
        fields = [ordinal,1,t['submit'],t['end'],0,[1,t['wait'],t['wait']]]+[[0,0,0]]*5
        graphs = [ordinal,(step+1)*2048+j,1,1,0,0,0,0,0,0]
        lines.extend(['G01_TG '+json.dumps(fields),'G01_GRAPH '+json.dumps(graphs)])
    jobs.append(dict(decode_calls=128,mtp_drafted_tokens=0,mtp_accepted_tokens=0,
                     checkpoint_decode_ns=total))
_, points = timeline(lines,jobs)
assert len(points)==4 and all(len(p['calls'])==128 and p['outside']==0 for p in points)
assert points[2]['calls'][0]['position']==6144
reject(lambda: timeline(lines[:-1],jobs), 'dispatch count')
for idx,value,why in [(0,44,'logical position'),(1,8192,'logical position'),(6,1,'graph accounting')]:
    bad=graphs.copy()
    bad[idx]=value
    reject(lambda: timeline(lines[:-1]+['G01_GRAPH '+json.dumps(bad)], jobs), why)
print('CPU fixture only: four increments, 516 reader tickets and 8,192 decode rows')
