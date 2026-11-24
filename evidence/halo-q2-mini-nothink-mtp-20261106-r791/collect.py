# SPDX-License-Identifier: MIT
"""Collect one retired Mini window, including failures, without model payloads."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import selectors
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

H=Path(__file__).resolve().parent
ROOT=H.parents[1]
SSH=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15',
     '-o','ServerAliveInterval=10','-o','ServerAliveCountMax=3',
     '-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','python3 -B -']


def sha(path):
    with path.open('rb')as source:return hashlib.file_digest(source,'sha256').hexdigest()


def validate_member(member,label,seen,total,limits):
    path=PurePosixPath(member.name)
    if (path.is_absolute()or not path.parts or path.parts[0]!=label or '..'in path.parts or
        member.name in seen or not(member.isfile()or member.isdir())or member.size<0 or
        member.size>limits['per_file_bytes']or total+member.size>limits['uncompressed_bytes']):
        raise ValueError('Unsafe or oversized Mini evidence member: '+member.name)
    if member.isdir()and member.size:raise ValueError('Nonempty directory member')
    if len(path.parts)==1 and not member.isdir():raise ValueError('Evidence root must be a directory')
    seen.add(member.name)
    return path,total+member.size


def extract_archive(input_stream,base,label,limits):
    assert not(base/label).exists(),'Refuse to overwrite collected evidence'
    total=0;seen=set()
    with tarfile.open(fileobj=input_stream,mode='r|')as stream:
        for member in stream:
            path,total=validate_member(member,label,seen,total,limits)
            target=base/Path(*path.parts)
            if member.isdir():target.mkdir(parents=True,exist_ok=True);continue
            target.parent.mkdir(parents=True,exist_ok=True)
            data=stream.extractfile(member);assert data is not None
            with target.open('xb')as output:
                remaining=member.size
                while remaining:
                    block=data.read(min(remaining,1024**2));assert block,'Truncated evidence file'
                    output.write(block);remaining-=len(block)
    return dict(headers=len(seen),file_bytes=total)


def metadata(plan,want):
    # Strong/release metadata only; no model payload is opened or hashed.
    source='P='+repr(plan)+'\nWANT='+repr(want)+'\n'+r'''import hashlib,json
from pathlib import Path
p=P;root=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(root/'plan.json')==WANT
strong=json.loads((root/'strong-closure.json').read_bytes());release=json.loads((root/'release.json').read_bytes())
assert strong['plan_sha256']==release['plan_sha256']==WANT
assert release['future_grant']is False and release['strong_closure_sha256']==sha(root/'strong-closure.json')
assert json.loads((root/'external-check-exit.json').read_bytes())['actual_exit_code']==0
external=json.loads((root/'external-check.json').read_bytes());assert external['passed']is True
admission=json.loads((root/'admission.json').read_bytes());proc=Path('/proc',str(admission['supervisor_pid']),'stat')
if proc.exists():
 fields=proc.read_text().rsplit(') ',1)[1].split()
 assert fields[0]in ('Z','X')or int(fields[19])!=admission['supervisor_start_ticks'],'Keeper still live'
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot_id']
assert not list(Path('/sys/class/kfd/kfd/proc').iterdir())
tail=json.loads(Path(p['registry_path']).read_bytes().splitlines()[-1])
assert tail['event']=='window_release'and tail['label']==p['label']and tail['receipt_sha256']==sha(root/'release.json')
print(json.dumps(dict(passed=True,plan_sha256=WANT,strong_sha256=sha(root/'strong-closure.json'),
 release_sha256=sha(root/'release.json'),external_sha256=sha(root/'external-check.json'),
 terminal_sha256={n:sha(root/n)for n in ('strong-closure.json','release.json','external-check.json','external-check-exit.json','external-check.stderr')},
 collection_bytes=strong.get('collection_bytes'),artifact_count=len(strong['artifact_hashes']),
 original_operational_passed=strong['passed'],registry_tail=tail,new_GPU_work=False)))
'''
    result=subprocess.run(SSH,input=source.encode(),capture_output=True,timeout=60)
    (H/'collection-preflight.stdout').write_bytes(result.stdout)
    (H/'collection-preflight.stderr').write_bytes(result.stderr)
    (H/'collection-preflight-exit.json').write_text(json.dumps(dict(actual_exit_code=result.returncode,GPU_used=False))+'\n')
    assert result.returncode==0,result.stderr.decode(errors='replace')
    return json.loads(result.stdout)


def main():
    plan=json.loads((H/'window-plan.json').read_bytes());want=sha(H/'window-plan.json')
    assert want==(H/'window-plan.sha256').read_text().strip()
    assert not(H/plan['label']).exists(),'Collected evidence already exists; refuse overwrite'
    meta=metadata(plan,want);assert meta['passed']
    limits=plan['collection_limits']
    size=meta['collection_bytes']
    assert type(size)is int and 0<size<=limits['uncompressed_bytes']
    assert shutil.disk_usage(H).free>=2*size+64*1024**2,'Insufficient local evidence space'
    source='P='+repr(plan)+'\nMETA='+repr(meta)+'\n'+r'''import hashlib,json,os,signal,subprocess,sys,time
from pathlib import Path
p=P;root=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert sha(root/'strong-closure.json')==META['strong_sha256']and sha(root/'release.json')==META['release_sha256']
assert all(sha(root/n)==digest for n,digest in META['terminal_sha256'].items())
assert not list(Path('/sys/class/kfd/kfd/proc').iterdir())
argv=['nice','-n','10','tar','-I','/usr/bin/zstd -q -T1 -3','-cf','-',
 '--exclude='+p['label']+'/synapse-lie-server','--exclude=supervisor.log','-C',str(root.parent),p['label']]
env=dict(os.environ,HIP_VISIBLE_DEVICES='-1',ROCR_VISIBLE_DEVICES='-1',CUDA_VISIBLE_DEVICES='-1')
child=subprocess.Popen(argv,stdout=sys.stdout.buffer,stderr=subprocess.PIPE,start_new_session=True,env=env)
start=time.monotonic();error=None
try:
 while child.poll()is None:
  assert time.monotonic()-start<900,'Archive transfer timeout'
  sensors=[x for d in Path('/sys/class/hwmon').glob('hwmon*')if(d/'name').read_text().strip()=='k10temp'for x in d.glob('temp*_input')]
  assert sensors and all(-40000<int(x.read_text())<=100000 for x in sensors),'CPU thermal bound'
  time.sleep(.5)
except BaseException as exc:error=repr(exc)
finally:
 if child.poll()is None:
  os.killpg(child.pid,signal.SIGTERM)
  try:child.wait(timeout=10)
  except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
 _,stderr=child.communicate()
 print(json.dumps(dict(actual_exit_code=child.returncode,error=error,elapsed_s=time.monotonic()-start,stderr=stderr.decode(errors='replace'),GPU_used=False)),file=sys.stderr)
raise SystemExit(1 if error else child.returncode)
'''
    archive=H/'collected.tar.zst';started=time.monotonic()
    with archive.open('xb')as target,(H/'collection-transport.stderr').open('xb')as errors,tempfile.TemporaryFile()as script:
        script.write(source.encode());script.seek(0)
        child=subprocess.Popen(SSH,stdin=script,stdout=subprocess.PIPE,stderr=errors,start_new_session=True)
        try:
            total=0
            with selectors.DefaultSelector()as selector:
                selector.register(child.stdout,selectors.EVENT_READ)
                while True:
                    assert time.monotonic()-started<=limits['transfer_timeout_seconds'],'Bounded transfer timeout'
                    if not selector.select(1):continue
                    block=os.read(child.stdout.fileno(),1024**2)
                    if not block:break
                    total+=len(block)
                    assert total<=limits['compressed_bytes'],'Compressed evidence exceeds bound'
                    target.write(block)
            target.flush()
            assert child.wait(timeout=10)==0,'Remote archive command failed'
        finally:
            if child.poll()is None:
                child.terminate()
                try:child.wait(timeout=10)
                except subprocess.TimeoutExpired:child.kill();child.wait()
            (H/'collection-transport-exit.json').write_text(json.dumps(dict(actual_exit_code=child.returncode,archive_bytes=archive.stat().st_size,GPU_used=False))+'\n')
    decoder=subprocess.Popen(['/usr/bin/zstd','-q','-d','-c',str(archive)],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        extraction=extract_archive(decoder.stdout,H,plan['label'],limits)
        while decoder.stdout.read(1024**2):pass
        decoder.stdout.close();error=decoder.stderr.read();assert decoder.wait(timeout=10)==0,error
    finally:
        if decoder.poll()is None:decoder.terminate();decoder.wait(timeout=10)
    root=H/plan['label'];strong=json.loads((root/'strong-closure.json').read_bytes())
    assert sha(root/'plan.json')==want and sha(root/'strong-closure.json')==meta['strong_sha256']
    assert sha(root/'release.json')==meta['release_sha256']and sha(root/'external-check.json')==meta['external_sha256']
    expected=(set(strong['artifact_hashes'])-{'synapse-lie-server'})|set(meta['terminal_sha256'])
    actual={str(path.relative_to(root))for path in root.rglob('*')if path.is_file()}
    assert actual==expected,dict(missing=sorted(expected-actual),unexpected=sorted(actual-expected))
    for name,digest in meta['terminal_sha256'].items():assert sha(root/name)==digest,name
    for name,digest in strong['artifact_hashes'].items():
        path=ROOT/plan['local_inputs'][name]if name=='synapse-lie-server'else root/name
        assert sha(path)==digest,name
    review=json.loads((root/'independent-review.json').read_bytes())
    out=dict(passed=True,inventory_verified=True,plan_sha256=want,strong_sha256=meta['strong_sha256'],
        release_sha256=meta['release_sha256'],external_passed=True,artifact_hashes_verified=len(strong['artifact_hashes']),
        original_operational_passed=strong['passed'],original_review_passed=review['passed'],
        original_all_tasks_passed=review.get('all_tasks_passed'),original_reward_one=review.get('reward_one'),
        extraction=extraction,
        archive_sha256=sha(archive),archive_bytes=archive.stat().st_size,
        new_GPU_work=False,quality_verdicts_unchanged=True,elapsed_s=time.monotonic()-started)
    (H/'collection-verification.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out))


if __name__=='__main__':main()
