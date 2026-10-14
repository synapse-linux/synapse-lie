#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Complete imported speculative path, with the idle reference left stopped."""
from pathlib import Path
import fcntl,hashlib,importlib.util,json,os,signal,subprocess,time
ROOT=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP=ROOT/'capsules/83a3df4992267f92'
OUT=ROOT/'evidence/tensorfold-drafts-model-r2'
EXE=ROOT/'builds/tensorfold-drafts-r1/release/synapse-lie-bench'
MODEL=Path('/home/paperboy/.cache/huggingface/hub/models--Vontra--Qwen3.8-Flash-Next-MLX-4bit-MTP/snapshots/dadefa8066e3be900a0d148d0f5a2f4eb1cf6534')
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def main():
 OUT.mkdir(exist_ok=False)
 observer=module('speculative_observer',CAP/'tools/spark-run.py')
 runner=module('speculative_container',CAP/'tools/spark-container.py')
 lock=ROOT/'coordination/gpu.lock';lease=os.open(lock,os.O_RDWR|os.O_CLOEXEC|os.O_NOFOLLOW)
 record={'started_ns':time.time_ns(),'supervisor':observer.identity(os.getpid()),'source_capsule':str(CAP),
         'driver_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         'reference_policy':'test-only-no-automatic-restart','arms':[],'errors':[],'exit_code':125,
         'scope':'Complete unchanged TensorFold recipe path; MTP6/confidence0.6 plus original prompt-lookup enabled; short prose repeated, 128K structured single observations; C1, 256-output cap; not native C17 MTP implementation'}
 interrupted=[];old={s:signal.getsignal(s) for s in [signal.SIGINT,signal.SIGTERM]}
 for s in old:signal.signal(s,lambda sig,frame:interrupted.append(sig))
 def save(name,value):(OUT/name).write_text(json.dumps(value,indent=2)+'\n')
 def reference():
  assert observer.reference_processes()=={},'Reference must remain stopped'
  x=json.loads(observer.query(['docker','inspect',observer.REFERENCE_CONTAINER]))[0]
  assert not x['State']['Running'] and x['State']['Pid']==0
  return x
 before=None
 try:
  fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
  record['lease']=observer.check_lease(lease,lock)
  assert (record['lease']['device'],record['lease']['inode'])==(66306,35395086)
  before=reference();save('reference-before.json',before)
  for mode in ['debug','asan','release']:
   p=ROOT/'evidence/tensorfold-drafts-build-r1'/mode
   r=json.loads((p/'result.json').read_text())
   assert r['exit_code']==r['container_exit_code']==0 and r['container_removed'],mode
   assert '100% tests passed, 0 tests failed out of 3' in (p/'command.log').read_text()
  record['executable_sha256']=hashlib.sha256(EXE.read_bytes()).hexdigest()
  cache=ROOT/'cache/tensorfold-path-r1';assert cache.is_dir()
  mounts=[(str(CAP),str(CAP),False),(str(EXE.parent),str(EXE.parent),False),
          (str(MODEL.parents[1]),str(MODEL.parents[1]),False),(str(OUT),str(OUT),True),(str(cache),str(cache),True)]
  env={'TENSORFOLD_PREFILL_ROWS':'2048','TENSORFOLD_MTP_COPY':'1',
       'HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','TOKENIZERS_PARALLELISM':'false',
       'PYTHONDONTWRITEBYTECODE':'1','LC_ALL':'C','MAX_JOBS':'2',
       'TORCH_EXTENSIONS_DIR':str(cache/'torch'),'TRITON_CACHE_DIR':str(cache/'triton')}
  prepare=OUT/'prepare';prepare.mkdir()
  body='''from pathlib import Path
import hashlib,json,sys
sys.path.insert(0,ROOT+'/third_party/tensorfold-path/src')
from tokenizers import Tokenizer
from tensorfold.cuda.server import ChatTemplate
model=Path(MODEL);out=Path(OUT)
tokenizer=Tokenizer.from_file(str(model/'tokenizer.json'))
template=ChatTemplate(model)
text='Explain why the sky is blue in a few paragraphs.'
rendered=template.render([{'role':'user','content':text}],tools=None,enable_thinking=True)
ids=tokenizer.encode(rendered,add_special_tokens=False).ids
(out/'prose.tokens').write_text(' '.join(map(str,ids))+'\\n')
receipt={'text':text,'thinking':True,'tokens':len(ids),'ids':ids,'sha256_i32_le':hashlib.sha256(b''.join(i.to_bytes(4,'little') for i in ids)).hexdigest(),'tokenizer':'original imported CUDA ChatTemplate and Tokenizer.from_file'}
(out/'prose-prompt.json').write_text(json.dumps(receipt,indent=2)+'\\n')
print(json.dumps(receipt))
'''
  body='ROOT='+repr(str(CAP))+'\nMODEL='+repr(str(MODEL))+'\nOUT='+repr(str(OUT))+'\n'+body
  code=runner.run(ROOT,CAP,prepare,['python3','-B','-c',body],mounts=mounts,
                  env=dict(env,CUDA_VISIBLE_DEVICES=''),budget_mib=4096,timeout=300,lease_fd=lease)
  assert code==0,'Physical prompt preparation failed'
  original=ROOT/'evidence/tensorfold-path-long-r2/131072.tokens'
  long_ids=[int(x) for x in original.read_text().split()]
  assert len(long_ids)==131072
  digest=hashlib.sha256(b''.join(i.to_bytes(4,'little') for i in long_ids)).hexdigest()
  assert digest=='5c9e6a9f230b5311c0f68891bbfbf342788a01c9cfbfc25aea8aa36e749ecda1'
  (OUT/'131072.tokens').write_bytes(original.read_bytes())
  record.update(environment=env,mounts=mounts,long_prompt_sha256_i32_le=digest,thermal_profile='fan-controller-firmware-margin-v1')
  observed={}
  for workload,tokens,temp,warmups,repetitions in [('prose','prose.tokens','1',1,5),('128k','131072.tokens','0',0,1)]:
   for entry in ['python-direct','c17-embedded']:
    if interrupted:raise RuntimeError('Interrupted before model arm')
    name=workload+'-'+entry;proof=OUT/name;proof.mkdir()
    output=OUT/(name+'.jsonl')
    command=['python3','-B',str(CAP/'tools/tensorfold-path-bench.py')] if entry=='python-direct' else [str(EXE)]
    command+=['--root',str(CAP),'--model',str(MODEL),'--tokens',str(OUT/tokens),'--output',str(output),
              '--context','262144','--slots','5','--depth','6','--drafts','on','--concurrency','1',
              '--output-tokens','256','--warmups',str(warmups),'--repetitions',str(repetitions),
              '--temperature',temp,'--top-k','20','--top-p','.95','--seed','1234']
    arm={'name':name,'workload':workload,'entry':entry,'argv':command};record['arms'].append(arm);save('plan.json',record)
    print(json.dumps({'event':'arm_start','arm':name}),flush=True)
    arm['exit_code']=runner.run(ROOT,CAP,proof,command,mounts=mounts,env=env,gpu=True,
                               budget_mib=112640,timeout=3600,lease_fd=lease,thermal_profile=record['thermal_profile'])
    save('plan.json',record);assert arm['exit_code']==0,'Speculative model arm failed: '+name
    rows=[json.loads(x) for x in output.read_text().splitlines()]
    assert rows[-1]=={'event':'complete','exit_code':0}
    trials=[x for x in rows if x['event']=='trial'];assert len(trials)==warmups+repetitions
    for trial in trials:
     r=trial['requests'][0];stats=r['upstream_stats']
     assert trial['draft'] and trial['concurrency']==1 and stats['drafts'] and stats['cached']==0
     assert r['outputs']>32 and stats['drafted']>0 and stats['accepted']>0
    observed[name]=trials
    print(json.dumps({'event':'arm_complete','arm':name,'load_ns':rows[0]['load_ns'],
                     'metrics':[{'outputs':t['requests'][0]['outputs'],'decode_tps':t['requests'][0]['inter_output_tps'],
                                 'prefill_tps':t['requests'][0]['prefill_to_sample_tps'],
                                 'stats':t['requests'][0]['upstream_stats']} for t in trials]}),flush=True)
  comparison={}
  for workload in ['prose','128k']:
   expected=observed[workload+'-python-direct'][0]['requests'][0]['ids']
   assert all(t['requests'][0]['ids']==expected for entry in ['python-direct','c17-embedded'] for t in observed[workload+'-'+entry])
   comparison[workload]={'output_ids_equal':True,'outputs':len(expected),'expected':expected}
  ar=json.loads((ROOT/'evidence/tensorfold-path-long-r2/comparison-131072.json').read_text())['expected']
  comparison['128k']['qualified_ar_prefix_32_equal']=comparison['128k']['expected'][:32]==ar
  save('comparison.json',comparison)
  assert comparison['128k']['qualified_ar_prefix_32_equal'],'Speculative output disagrees with qualified AR prefix'
 except BaseException as exc:
  record['errors'].append({'phase':'prepare-or-run','type':type(exc).__name__,'message':str(exc)})
 finally:
  try:
   observer.check_lease(lease,lock)
   after=reference();save('reference-after.json',after)
   if before:
    for field in ['Config','HostConfig','Image','Id']:assert before[field]==after[field],field
    canonical=lambda x:sorted(json.dumps(y,sort_keys=True,separators=(',',':')) for y in x)
    assert canonical(before['Mounts'])==canonical(after['Mounts'])
   record['reference_stopped']=True;record['reference_configuration_preserved']=True
   assert not observer.query(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits']).strip(),'GPU remains occupied'
   record['gpu_free']=True
  except BaseException as exc:record['errors'].append({'phase':'postflight','type':type(exc).__name__,'message':str(exc)})
  record['ended_ns']=time.time_ns();record['signals']=interrupted;record['exit_code']=125 if record['errors'] else 0
  save('result.json',record);os.close(lease)
  for sig,handler in old.items():signal.signal(sig,handler)
 print(json.dumps(record),flush=True);return record['exit_code']
if __name__=='__main__':raise SystemExit(main())
