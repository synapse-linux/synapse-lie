# SPDX-License-Identifier: MIT
"""Read-only task counts of the recorded owned benchmark process."""
from pathlib import Path
import argparse
import collections
import importlib.util
import json
import os
import time

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--evidence',required=True,type=Path)
p.add_argument('--observer',required=True,type=Path)
p.add_argument('--tag',default='thread-watch')
a=p.parse_args()
if not a.tag or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in a.tag):
    p.error('Expected a simple observation tag')
root=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
out=a.evidence.resolve(strict=True)
if not out.is_relative_to(root/'evidence') or not a.observer.resolve(strict=True).is_relative_to(root/'capsules'):
    p.error('Expected owned evidence and immutable observer paths')
spec=importlib.util.spec_from_file_location('thread_watch_observer',a.observer)
o=importlib.util.module_from_spec(spec);spec.loader.exec_module(o)
record={'supervisor':o.identity(os.getpid()),'started_ns':time.time_ns(),'exit_code':125,'errors':[],
        'scope':'Read-only Linux task snapshot of recorded owned container init; no inference worker or GPU client added'}
def save():
    (out/(a.tag+'-result.json')).write_text(json.dumps(record,indent=2)+'\n')
save();seen=set();deadline=time.monotonic()+12000
labels=[line.split('\t',1)[0] for line in (out/'main-plan.tsv').read_text().splitlines()]
try:
    with (out/(a.tag+'-threads.jsonl')).open('x') as log:
        while time.monotonic()<deadline:
            for arm in ('reactive','control'):
                start=out/arm/'start.json';data=out/(arm+'.jsonl')
                if not start.exists() or not data.exists():continue
                identity=json.loads(start.read_text()).get('child')
                if not identity:continue
                events=[json.loads(line) for line in data.read_text().splitlines() if line.strip()]
                if not events or events[-1].get('event')=='complete':continue
                count=sum(v.get('event')=='trial' for v in events)
                if count>=len(labels):continue
                label=labels[count]
                if label not in ('code_c1_t0','code_c2_t0','code_c4_t0','prefill_65536_t0'):continue
                current=o.identity(identity['pid'])
                if not current or current['start_ticks']!=identity['start_ticks']:continue
                proc=Path('/proc')/str(identity['pid'])
                status=dict(line.split(':',1) for line in (proc/'status').read_text().splitlines() if ':' in line)
                names=collections.Counter((t/'comm').read_text().strip() for t in (proc/'task').iterdir())
                key=(arm,label,int(status['Threads']),tuple(sorted(names.items())))
                if key in seen:continue
                after=o.identity(identity['pid'])
                if not after or after['start_ticks']!=identity['start_ticks']:continue
                value={'timestamp_ns':time.time_ns(),'arm':arm,'workload':label,'identity':identity,
                       'threads':int(status['Threads']),'task_names':dict(names),'task_total':sum(names.values()),
                       'phase':'before next completed workload record; includes external idle and inference; begin line can be stdio-buffered'}
                log.write(json.dumps(value,separators=(',',':'))+'\n');log.flush();seen.add(key)
            receipt=out/'result.json'
            if receipt.exists() and json.loads(receipt.read_text()).get('ended_ns'):break
            time.sleep(.5)
        else:raise RuntimeError('Owned observation timeout')
    record['samples']=len(seen);record['exit_code']=0
except BaseException as error:
    record['errors'].append({'type':type(error).__name__,'message':str(error)})
finally:
    record['ended_ns']=time.time_ns();save()
print(json.dumps(record),flush=True)
raise SystemExit(record['exit_code'])
