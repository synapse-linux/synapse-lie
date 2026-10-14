#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Owned C17/CUDA sampling controls; the pinned reference remains stopped."""
from pathlib import Path
import fcntl,hashlib,importlib.util,json,os,signal,time
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP=ROOT/'capsules/c96f78d2659355ce';BUILD=ROOT/'builds/native-sampling-cuda-r1'
OUT=ROOT/'evidence/native-sampling-model-r1';EXE=BUILD/'synapse-lie-bench'
MODEL=Path('/home/paperboy/.cache/huggingface/hub/models--Vontra--Qwen3.8-Flash-Next-MLX-4bit-MTP/snapshots/dadefa8066e3be900a0d148d0f5a2f4eb1cf6534')
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def main():
 OUT.mkdir(exist_ok=False);observer=module('sampling_observer',CAP/'tools/spark-run.py');runner=module('sampling_runner',CAP/'tools/spark-container.py')
 lease=os.open(ROOT/'coordination/gpu.lock',os.O_RDWR|os.O_CLOEXEC|os.O_NOFOLLOW)
 record={'started_ns':time.time_ns(),'supervisor':observer.identity(os.getpid()),'source_capsule':str(CAP),'executable_sha256':hashlib.sha256(EXE.read_bytes()).hexdigest(),
         'driver_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'reference_policy':'test-only-no-automatic-restart','arms':[],'errors':[],'exit_code':125,
         'scope':'Autonomous C17/CUDA full48-layer AR, shared reactive generator; same native executable/settings/prompts, host/device sampling controls; MTP/vision not implemented by this fork'}
 signals=[];old={s:signal.getsignal(s) for s in [signal.SIGINT,signal.SIGTERM]}
 for s in old:signal.signal(s,lambda n,f:signals.append(n))
 def save(name,x):(OUT/name).write_text(json.dumps(x,indent=2)+'\n')
 def reference():
  assert observer.reference_processes()=={}
  x=json.loads(observer.query(['docker','inspect',observer.REFERENCE_CONTAINER]))[0]
  assert not x['State']['Running'] and x['State']['Pid']==0;return x
 before=None
 try:
  fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB);record['lease']=observer.check_lease(lease,ROOT/'coordination/gpu.lock')
  assert (record['lease']['device'],record['lease']['inode'])==(66306,35395086)
  before=reference();save('reference-before.json',before)
  for mode in ['debug','asan','release']:
   p=ROOT/'evidence/native-sampling-build-r2'/mode;r=json.loads((p/'result.json').read_text())
   assert r['exit_code']==r['container_exit_code']==0 and r['container_removed']
   assert '100% tests passed, 0 tests failed out of 6' in (p/'command.log').read_text()
  r=json.loads((ROOT/'evidence/native-sampling-cuda-build-r1/result.json').read_text());assert r['exit_code']==r['container_exit_code']==0 and r['container_removed']
  for name in ['sampler','generation','session','sampling-memcheck','sampling-initcheck','sampling-racecheck','generation-memcheck']:
   parent='native-sampling-gpu-r2' if name in ['sampling-racecheck','generation-memcheck'] else 'native-sampling-gpu-r1'
   p=ROOT/'evidence'/parent/name;r=json.loads((p/'result.json').read_text());assert r['exit_code']==r['container_exit_code']==0 and r['container_removed'],name
  prior=ROOT/'evidence/tensorfold-drafts-model-r2'
  paths={'prose':prior/'prose.tokens','128k':ROOT/'evidence/tensorfold-path-long-r2/131072.tokens','8k':ROOT/'evidence/hc-fusion-model-r1/8192.tokens'}
  prompts={}
  for name,path in paths.items():
   data=path.read_bytes();ids=[int(x) for x in data.split()];expected=64 if name=='prose' else 131072 if name=='128k' else 8192
   assert len(ids)==expected;target=OUT/(name+'.tokens');target.write_bytes(data)
   prompts[name]={'tokens':len(ids),'sha256_i32_le':hashlib.sha256(b''.join(i.to_bytes(4,'little') for i in ids)).hexdigest(),'path':str(target)}
  assert prompts['128k']['sha256_i32_le']=='5c9e6a9f230b5311c0f68891bbfbf342788a01c9cfbfc25aea8aa36e749ecda1'
  record['prompts']=prompts;save('prompts.json',prompts)
  mounts=[(str(CAP),str(CAP),False),(str(BUILD),str(BUILD),False),(str(MODEL.parents[1]),str(MODEL.parents[1]),False),(str(OUT),str(OUT),True)]
  runs={}
  for workload,outputs,temp,warmups,reps in [('prose',256,'1',1,5),('8k',32,'0',1,5),('128k',256,'0',0,1)]:
   for sampling in ['host','device']:
    if signals:raise RuntimeError('Interrupted before native model arm')
    name=workload+'-'+sampling;proof=OUT/name;proof.mkdir();output=OUT/(name+'.jsonl')
    argv=[str(EXE),'--model',str(MODEL),'--tokens',prompts[workload]['path'],'--output',str(output),'--context','262144','--chunk','2048',
          '--output-tokens',str(outputs),'--concurrency','1','--kv-bits','8','--io-workers','16','--memory-budget-mib','112640','--timeout','1800',
          '--warmups',str(warmups),'--repetitions',str(reps),'--temperature',temp,'--top-k','20','--top-p','.95','--seed','1234','--sampling',sampling]
    arm={'name':name,'argv':argv};record['arms'].append(arm);save('plan.json',record);print(json.dumps({'event':'arm_start','name':name}),flush=True)
    arm['exit_code']=runner.run(ROOT,CAP,proof,argv,mounts=mounts,env={'LC_ALL':'C'},gpu=True,budget_mib=112640,timeout=3600,lease_fd=lease,thermal_profile='fan-controller-firmware-margin-v1')
    save('plan.json',record);assert arm['exit_code']==0,name
    rows=[json.loads(x) for x in output.read_text().splitlines()];run_rows=[x for x in rows if x['event']=='run'];requests=[x for x in rows if x['event']=='request'];assert len(run_rows)==len(requests);trials=[dict(r,requests=[q]) for r,q in zip(run_rows,requests)]
    assert len(trials)==warmups+reps
    for t in trials:
     assert t['status']==0 and t['sampling_backend']==sampling and len(t['requests'])==1
     q=t['requests'][0];assert q['outputs']==outputs and len(q['ids'])==outputs and q['outcome']==0
     q['prefill_to_sample_tps']=q['prompt_tokens']*1e9/q['prefill_to_sample_ns'];q['inter_output_tps']=(q['outputs']-1)*1e9/(q['last_output_ns']-q['ttft_ns'])
    runs[name]=trials
    print(json.dumps({'event':'arm_complete','name':name,'outputs':outputs,'trials':len(trials),'metrics':[{'pp':t['requests'][0]['prefill_to_sample_tps'],'tg':t['requests'][0]['inter_output_tps']} for t in trials]}),flush=True)
   expected=runs[workload+'-host'][0]['requests'][0]['ids']
   assert all(t['requests'][0]['ids']==expected for mode in ['host','device'] for t in runs[workload+'-'+mode]),workload
   save(workload+'-equivalence.json',{'full_native_host_device_ids_equal':True,'outputs':outputs,'ids':expected})
  imported=json.loads((prior/'comparison.json').read_text());comparison={}
  for workload in ['prose','128k']:
   a=runs[workload+'-device'][0]['requests'][0]['ids'];b=imported[workload]['expected']
   mismatch=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),None)
   comparison[workload]={'original_imported_full_ids_equal':a==b,'first_mismatch':mismatch,'native':a,'original':b}
  save('upstream-equivalence.json',comparison)
 except BaseException as exc:record['errors'].append({'phase':'prepare-or-run','type':type(exc).__name__,'message':str(exc)})
 finally:
  try:
   observer.check_lease(lease,ROOT/'coordination/gpu.lock');after=reference();save('reference-after.json',after)
   if before:
    for field in ['Config','HostConfig','Image','Id']:assert before[field]==after[field],field
    canonical=lambda x:sorted(json.dumps(y,sort_keys=True,separators=(',',':')) for y in x)
    assert canonical(before['Mounts'])==canonical(after['Mounts'])
   assert not observer.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip()
   record.update(reference_stopped=True,reference_configuration_preserved=True,gpu_free=True)
  except BaseException as exc:record['errors'].append({'phase':'postflight','type':type(exc).__name__,'message':str(exc)})
  record.update(ended_ns=time.time_ns(),signals=signals,exit_code=125 if record['errors'] else 0);save('result.json',record);os.close(lease)
  for s,h in old.items():signal.signal(s,h)
 print(json.dumps(record),flush=True);return record['exit_code']
if __name__=='__main__':raise SystemExit(main())
