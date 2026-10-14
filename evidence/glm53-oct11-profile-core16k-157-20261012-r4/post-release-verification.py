#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
import datetime, fcntl, hashlib, json, os, pathlib, socket, subprocess, time
root=pathlib.Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie')
boot='be3e89fd-955b-47a4-a385-11c3ad98bb78'
label='glm53-oct11-profile-core16k-157-20261012-r4'
expected_model=(53,786094,96505816384,1787989371366313995,1787989421761133727,1787939182094821252)
epoch=root/'run/gpu-coordination/epochs'/boot
paths=[root/'run/root-terminal-bench-r16/client.lock',pathlib.Path('/home/paperboy/workspace/projects/cachyos/ai/ds4-gufo/qualification/.pipeline.lock'),pathlib.Path('/home/paperboy/.local/state/ds4-kernel-work/20260927T161150Z-qwen-hip-prefill/download-gufo-native/download.lock'),pathlib.Path('/home/paperboy/.local/state/ds4-kernel-work/20260927T161150Z-qwen-hip-prefill/.qualification.lock'),epoch/'gpu.lock']
identities=[{'pid':1025481,'start':38993485,'pgrp':1025478}]
model=pathlib.Path('/home/paperboy/ds4-launcher/models/gguf/GLM-5.3-Flash-Q2.gguf')
def pidrow(pid):
 try:
  f=pathlib.Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
  return {'pid':pid,'state':f[0],'pgrp':int(f[2]),'start':int(f[19])}
 except FileNotFoundError: return None
def scan():
 found=[]
 for p in pathlib.Path('/proc').iterdir():
  if p.name.isdecimal():
   try:
    row=pidrow(int(p.name))
    if row and (row['pid']==1025481 or row['pgrp']==1025478): found.append(row)
   except PermissionError: pass
 return found
fds=[]
for p in paths:
 fd=os.open(p,os.O_RDWR|os.O_NOFOLLOW)
 try:
  fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
  st=os.fstat(fd)
  assert (st.st_dev,st.st_ino)==(53,[4486194,3232146,3206482,3228451,5078770][len(fds)])
  fds.append(fd)
 except BaseException:
  os.close(fd); raise
for fd in reversed(fds): fcntl.flock(fd,fcntl.LOCK_UN); os.close(fd)
registry=(epoch/'runs.jsonl').read_bytes(); tail=json.loads(registry.splitlines()[-1])
release=pathlib.Path(tail['receipt']); release_bytes=release.read_bytes()
assert tail['event']=='window_release' and tail['label']==label
assert hashlib.sha256(release_bytes).hexdigest()==tail['receipt_sha256']
r=json.loads(release_bytes); assert r['future_grant'] is False and r['passed'] is True
stat=model.stat(); ms=(stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns,stat.st_atime_ns)
assert ms==expected_model
kfd=sorted(os.listdir('/sys/class/kfd/kfd/proc')); assert not kfd
scans=[]
for _ in range(2):
 rows=scan(); assert not rows,rows
 scans.append(rows); time.sleep(.2)
ss=subprocess.run(['ss','-H','-ltn'],text=True,capture_output=True,check=True).stdout.splitlines()
listeners=[row for row in ss if ':8000 ' in row or ':19880 ' in row or row.rstrip().endswith(':8000') or row.rstrip().endswith(':19880')]
assert not listeners,listeners
print(json.dumps({'at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'passed':True,'label':label,'boot':boot,'registry_sha256':hashlib.sha256(registry).hexdigest(),'tail':tail,'five_original_locks_reacquired_and_released':len(paths),'owned_identities_and_groups_in_two_scans':[len(x) for x in scans],'kfd':kfd,'listeners_8000_19880':listeners,'model_stat':ms,'cpu_scans':[]},sort_keys=True))
