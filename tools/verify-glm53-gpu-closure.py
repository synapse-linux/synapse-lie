#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Independent exact-plan closure, no GPU/device/process mutation."""
import argparse,datetime,fcntl,hashlib,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def identity(pid):
    try:
        s=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return dict(pid=pid,start=int(s[19]),group=int(s[2]))
    except FileNotFoundError:return None
def same_process(saved):
    current=identity(saved['pid'])
    return current is not None and current['start']==saved['start'] and current['group']==saved['group']
p=argparse.ArgumentParser();p.add_argument('--plan',required=True);a=p.parse_args();plan=json.loads(Path(a.plan).read_text())
out=ROOT/'evidence'/plan['run_id'];assert not (out/'strong-closure.json').exists()
release=json.loads((out/'release.json').read_text());admission=json.loads((out/'admission.json').read_text());child=json.loads((out/'child.json').read_text())
assert release['event']=='release' and release['run_id']==plan['run_id']
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==plan['boot']
assert not same_process(admission['supervisor']) and not same_process(child)
groups=[x for d in Path('/proc').iterdir() if d.name.isdecimal() if (x:=identity(int(d.name))) and x['group']==child['group']];assert not groups
assert not os.listdir('/sys/class/kfd/kfd/proc')
collection=json.loads((out/'collection.json').read_text())
for name,h in collection['artifacts'].items():assert digest(out/name)==h,name
assert digest(out/'collection.json')==release['collection_sha256']
epoch=Path(plan['epoch']);registry=[json.loads(x) for x in (epoch/'runs.jsonl').read_text().splitlines()];assert registry[-1]==release
fd=os.open(epoch/'gpu.lock',os.O_RDWR|os.O_NOFOLLOW)
try:
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB);s=os.fstat(fd);assert dict(device=s.st_dev,inode=s.st_ino)==plan['lease']
    fcntl.flock(fd,fcntl.LOCK_UN)
finally:os.close(fd)
receipt=dict(at=datetime.datetime.now(datetime.timezone.utc).isoformat(),boot=plan['boot'],release_sha256=digest(out/'release.json'),supervisor_retired=True,child_retired=True,group_retired=True,kfd_clients=[],original_lease_free=True,artifacts_verified=True,actual_gpu_exit_code=release['actual_exit_code'])
with (out/'strong-closure.json').open('x') as f:json.dump(receipt,f,indent=2);f.write('\n')
print(json.dumps(receipt))
