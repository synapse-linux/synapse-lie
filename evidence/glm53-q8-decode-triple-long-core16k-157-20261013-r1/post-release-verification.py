# SPDX-License-Identifier: MIT
import fcntl, hashlib, json, os, pathlib, socket, time
ROOT=pathlib.Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie')
E=ROOT/'run/glm53-q8-decode-triple-long-core16k-157-20261013-r1/evidence'
BOOT='be3e89fd-955b-47a4-a385-11c3ad98bb78'
MODEL=pathlib.Path('/home/paperboy/ds4-launcher/models/gguf/GLM-5.3-Flash-Q2.gguf')
MODEL_WITNESS=(53,786094,96505816384,1787989371366313995,1787989421761133727,1787939182094821252)
LEASES=[(ROOT/'run/root-terminal-bench-r16/client.lock',53,4486194),(pathlib.Path('/home/paperboy/workspace/projects/cachyos/ai/ds4-gufo/qualification/.pipeline.lock'),53,3232146),(pathlib.Path('/home/paperboy/.local/state/ds4-kernel-work/20260927T161150Z-qwen-hip-prefill/download-gufo-native/download.lock'),53,3206482),(pathlib.Path('/home/paperboy/.local/state/ds4-kernel-work/20260927T161150Z-qwen-hip-prefill/.qualification.lock'),53,3228451),(ROOT/'run/gpu-coordination/epochs'/BOOT/'gpu.lock',53,5078770)]
def ident(pid):
 try:
  x=pathlib.Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
  return {'pid':pid,'state':x[0],'pgrp':int(x[2]),'start':int(x[19])}
 except (FileNotFoundError,ProcessLookupError): return None
def group_members(group):
 out=[]
 for p in pathlib.Path('/proc').iterdir():
  if p.name.isdecimal():
   try:
    x=ident(int(p.name))
    if x and x['pgrp']==group: out.append(x)
   except PermissionError: pass
 return out
def state():
 boot=pathlib.Path('/proc/sys/kernel/random/boot_id').read_text().strip()
 kfd=sorted(int(p.name) for p in pathlib.Path('/sys/class/kfd/kfd/proc').iterdir())
 cpu=[int(p.read_text())/1000 for d in pathlib.Path('/sys/class/hwmon').glob('hwmon*') if (d/'name').read_text().strip()=='k10temp' for p in d.glob('temp*_input')]
 st=MODEL.stat(); model=(st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns,st.st_atime_ns)
 return {'boot_id':boot,'kfd':kfd,'cpu_c':cpu,'model_stat':model}
closure=json.loads((E/'strong-closure.json').read_text())
ids=[closure['supervisor']]
groups={closure['supervisor']['pgrp']}
for p in E.glob('*.child.json'):
 x=json.loads(p.read_text()); ids.append(x); groups.add(x['pgrp'])
rows=[]
for scan in (1,2):
 s=state(); present=[]
 for expect in ids:
  got=ident(expect['pid'])
  if got and got['start']==expect['start']: present.append(got)
 live={g:group_members(g) for g in groups}; live={k:v for k,v in live.items() if v}
 ports={p:False for p in (8000,19880)}
 for p in ports:
  sock=socket.socket(); sock.settimeout(.2)
  try: sock.connect(('127.0.0.1',p)); ports[p]=True
  except OSError: pass
  finally: sock.close()
 rows.append({'scan':scan,'state':s,'owned_identities_present':present,'owned_groups_present':live,'ports_listening':ports})
 time.sleep(.2)
lock_results=[]
for path,dev,ino in LEASES:
 fd=os.open(path,os.O_RDWR|os.O_NOFOLLOW)
 try:
  st=os.fstat(fd); assert (st.st_dev,st.st_ino)==(dev,ino)==(path.stat().st_dev,path.stat().st_ino)
  fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
  fcntl.flock(fd,fcntl.LOCK_UN)
  lock_results.append({'path':str(path),'dev':dev,'inode':ino,'reacquired_and_released':True})
 finally: os.close(fd)
assert all(x['state']['boot_id']==BOOT and not x['state']['kfd'] and x['state']['model_stat']==MODEL_WITNESS and not x['owned_identities_present'] and not x['owned_groups_present'] and not any(x['ports_listening'].values()) for x in rows)
result={'event':'external_post_release_verification','run_id':'glm53-q8-decode-triple-long-core16k-157-20261013-r1','at':time.time(),'scans':rows,'five_original_locks':lock_results,'passed':True,'future_grant':False}
registry=ROOT/'run/gpu-coordination/epochs'/BOOT/'runs.jsonl'
result['registry_sha256']=hashlib.sha256(registry.read_bytes()).hexdigest()
result['registry_tail']=json.loads(registry.read_text().splitlines()[-1])
assert result['registry_tail']['event']=='window_release' and result['registry_tail']['label']=='glm53-q8-decode-triple-long-core16k-157-20261013-r1'
assert result['registry_tail']['receipt_sha256']==hashlib.sha256((E/'release.json').read_bytes()).hexdigest()
result['owned_identities_checked']=ids
result['owned_groups_checked']=sorted(groups)
print(json.dumps(result,sort_keys=True))
