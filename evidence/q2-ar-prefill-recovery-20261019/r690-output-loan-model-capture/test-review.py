# SPDX-License-Identifier: MIT
"""Synthetic parser and successful-child fixtures; never original-model evidence."""
import copy,hashlib,importlib.util,json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
assert all(os.environ.get(k)=='-1'for k in['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
p=json.loads((H/'method-draft.json').read_text());C=module('case',H/'core-case.py')
dump=subprocess.check_output([str(R/'build/output-loan-capture-r689/output-loan-formatter-normal')],stderr=subprocess.DEVNULL,text=True)
loan=json.loads(dump.strip().removeprefix('LIE_QWEN_OUTPUT_LOAN '));negative=[]
with tempfile.TemporaryDirectory(prefix='CPU-review-',dir=H)as tmp:
 root=Path(tmp)
 for name,path in p['local_inputs'].items():shutil.copy2(R/path,root/name)
 M=module('review',root/'review.py')
 (root/'plan.json').write_bytes((H/'method-draft.json').read_bytes());want=hashlib.sha256((root/'plan.json').read_bytes()).hexdigest()
 row=lambda event,**kw:dict(event=event,**kw)
 job=row('job',prompt_tokens=2048,prefill_tokens=2048,cached_tokens=0,output_tokens=1,output_ids=[11],finish='length',prefill_calls=1,decode_calls=1,prefill_scope='prepared_phase_elapsed')
 job.update({k:0 for k in['mtp_drafted_tokens','mtp_accepted_tokens','checkpoint_replayed_tokens','live_cached_tokens','ssd_cached_tokens','checkpoint_payload_bytes','checkpoint_capture_ns','checkpoint_restore_ns']})
 point=row('walk_point',prompt_tokens=2048,prefill_tokens=2048,cached_tokens=0,output_tokens=1,prefill_scope='core_sync_elapsed',restore_method='none')
 rows=[p['expected_identity'],row('input',physical_ids=json.loads((root/'tokens.json').read_text())[:2048]),row('core_ready'),row('kernel_dispatch'),job,point,row('sample',preparation=dict(available=True,reader_owned_bytes=5703936,tickets=0,io_outstanding=0,reader_output_bytes=0,io_failures=0)),row('complete',exit_code=0)]
 lines=['LIE_QWEN_ROW_STORAGE status=2 selected=0 reused=0 bytes=0 copy_ns=0 verify_ns=0 scratch_bytes=0 reader_status=0 close_status=0']
 for i in range(36):lines.append('LIE_QWEN_OUTPUT_LOAN '+json.dumps(dict(loan,sequence=i+1,weights=0x100000000+i*0x10000000+34)))
 for index in[0,1]:
  stem=str(index)+'-'+p['cases'][index]
  (root/(stem+'-command.json')).write_text(json.dumps(C.command_record(root,index,p)))
  (root/(stem+'-exit.json')).write_text(json.dumps(dict(actual_exit_code=0,model_exit_code=0,model_timed_out=False,error=None)))
  (root/(stem+'.jsonl')).write_text('\n'.join(map(json.dumps,rows))+'\n');(root/(stem+'.log')).write_text('\n'.join(lines)+'\n')
  for name in['created-storage.json',stem+'-storage.json']:(root/name).write_text(json.dumps(p['expected_source_storage']))
  images=root/(stem+'-images');images.mkdir();targets=[]
  for role in['parent','candidate']:
   data=(root/('expected-'+role+'.hsaco')).read_bytes()
   (images/('expected-'+role+'.hsaco')).write_bytes(data);(images/('loaded-'+role+'-storage.hsaco')).write_bytes(data+b'\0'*16)
   targets.append(dict(name=role,expected_prefix_bytes=len(data),loaded_storage_bytes=len(data)+16))
  (images/'loaded-codeobjects.json').write_text(json.dumps(dict(passed=True,targets=targets)))
 result=M.check(root,want);assert result['passed']and result['metadata_events']==72
 assert all(not r['loan_metadata']['all_recorded_payloads_aligned256']for r in result['runs']),'Reader must not assume aligned outcome'
 def corrupt(name,data,label):
  f=root/name;old=f.read_bytes();f.write_bytes(data)
  try:M.check(root,want)
  except(AssertionError,ValueError,KeyError,TypeError,subprocess.CalledProcessError):negative.append(label)
  else:raise AssertionError('Accepted '+label)
  finally:f.write_bytes(old)
 for index in[0,1]:
  stem=str(index)+'-'+p['cases'][index]
  corrupt(stem+'.log',('\n'.join(lines[:-1])+'\n').encode(),'missing-loan-'+str(index))
  corrupt(stem+'.log',('\n'.join(lines+[lines[-1]])+'\n').encode(),'extra-loan-'+str(index))
  corrupt(stem+'.log',('\n'.join(lines+['LIE_QWEN_OUTPUT_LOAN_ERROR'])+'\n').encode(),'capture-error-'+str(index))
  c=C.command_record(root,index,p);c['env_delta']['LIE_DIAG_OUTPUT_COMPLETE_TILE']=str(1-index)
  corrupt(stem+'-command.json',json.dumps(c).encode(),'wrong-arm-'+str(index))
  corrupt(stem+'-exit.json',json.dumps(dict(actual_exit_code=7,model_exit_code=7,model_timed_out=False,error=None)).encode(),'model-exit-'+str(index))
 stem='0-loan-control'
 for event,key,value in[('input','physical_ids',[0]),('job','output_ids',[0]),('job','output_tokens',2),('identity','prefix_cache_bytes',1),('sample','preparation',{})]:
  bad=copy.deepcopy(rows);next(r for r in bad if r['event']==event)[key]=value;corrupt(stem+'.jsonl',('\n'.join(map(json.dumps,bad))+'\n').encode(),event+'-'+key)
 for key,value in[('argv',C.command_record(root,0,p)['argv']+['--mtp']),('performance_assessed',True)]:
  c=C.command_record(root,0,p);c[key]=value;corrupt(stem+'-command.json',json.dumps(c).encode(),'command-'+key)
 corrupt(stem+'-storage.json',b'{}','storage')
 f=root/(stem+'-images/loaded-parent-storage.hsaco');data=f.read_bytes();corrupt(str(f.relative_to(root)),bytes([data[0]^1])+data[1:],'whole-image-prefix')
 # Execute the actual successful-child orchestration, not just its reader.
 success=root/'successful-child';success.mkdir()
 for name,path in p['local_inputs'].items():shutil.copy2(R/path,success/name)
 (success/'plan.json').write_bytes((H/'method-draft.json').read_bytes())
 (success/'CPU-rows.json').write_text(json.dumps(rows));(success/'CPU-log.txt').write_text('\n'.join(lines)+'\n')
 (success/'storage-inspect.py').write_text("import json,sys\nfrom pathlib import Path\nr=Path(sys.argv[1]);p=json.loads((r/'plan.json').read_text());(r/(sys.argv[2]+'-storage.json')).write_text(json.dumps(p['expected_source_storage']))\n")
 fake='''import json,sys
from pathlib import Path
out=Path(sys.argv[sys.argv.index('--output')+1]);r=out.parent;stem=out.stem
data=json.loads((r/'CPU-rows.json').read_text())
out.write_text('\\n'.join(json.dumps(row)for row in data)+'\\n')
print((r/'CPU-log.txt').read_text(),end='')
images=r/(stem+'-images');targets=[]
for role in['parent','candidate']:
 data=(r/('expected-'+role+'.hsaco')).read_bytes();(images/('loaded-'+role+'-storage.hsaco')).write_bytes(data)
 targets.append(dict(name=role,expected_prefix_bytes=len(data),loaded_storage_bytes=len(data)))
(images/'loaded-codeobjects.json').write_text(json.dumps(dict(passed=True,targets=targets)))
'''
 (success/'fixture-bench').write_text('#!'+sys.executable+'\n'+fake);(success/'fixture-bench').chmod(0o500)
 for index in[0,1]:
  child=subprocess.run([sys.executable,'-B',str(H/'core-case.py'),str(success),str(index)],capture_output=True,timeout=30)
  assert child.returncode==0,(index,child.stderr,(success/(str(index)+'-'+p['cases'][index]+'-exit.json')).read_text())
out=dict(passed=True,GPU_used=False,synthetic_method_fixture=True,current_model_capture=False,
 original_model_requests_simulated_only=2,actual_successful_child_flows_checked=True,
 arbitrary_nonzero_origins_accepted=True,negative_controls=negative,
 source_sha256={name:hashlib.sha256((H/name).read_bytes()).hexdigest()for name in['test-review.py','review.py','core-case.py']})
(H/'review-method-checks.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(dict(passed=True,GPU_used=False,negative_controls=len(negative),actual_successful_child_flows=2)))
