# SPDX-License-Identifier: MIT
"""Frozen independent metadata/input/output/image review, no throughput result."""
import collections,hashlib,importlib.util,json,sys,traceback
from pathlib import Path
s=importlib.util.spec_from_file_location('route_oracle',Path(__file__).with_name('loan-review.py'));Q=importlib.util.module_from_spec(s);s.loader.exec_module(Q)
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check_case(r,p,index):
 stem=str(index)+'-'+p['cases'][index];v=json.loads((r/(stem+'-command.json')).read_text());a=v['argv']
 assert v['diagnostic']is True and v['performance_assessed']is v['quality_assessed']is False and v['MTP_optimization_paused']is True
 flags={'--model':p['model_path'],'--output':str(r/(stem+'.jsonl')),'--rope-scaling':'yarn2','--prefill-chunk':'2048','--users':'1','--warmups':'0','--kv-live-session-cache':'off','--suite':'corpus-walk-core','--tokens-file':str(r/'tokens.json'),'--ctx-alloc':'262273','--ctx-start':'2048','--ctx-max':'2048','--step-incr':'2048','--gen-tokens':'1','--repetitions':'1','--kv-cache-ram-mb':'0','--restore':'auto'}
 assert a[0]==str(r/'fixture-bench')and len(a)==2*len(flags)+2 and a.count('--ignore-eos')==1 and '--mtp'not in a
 for k,value in flags.items():assert a.count(k)==1 and a[a.index(k)+1]==value,k
 environment=dict(p['fixed_environment'],LC_ALL='C',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LIE_QWEN_GDN_WINDOW8='0',LIE_BENCH_FORCE_SNAPSHOT='1',LIE_QWEN_PREFILL_SSM_SCHEDULE='0',LIE_QWEN_PREFILL_SSM_TILE128='0',LIE_DIAG_CODEOBJECT_DIRECTORY=str(r/(stem+'-images')))
 environment['LIE_DIAG_OUTPUT_COMPLETE_TILE']=str(index)
 assert v['env_delta']==environment
 ex=json.loads((r/(stem+'-exit.json')).read_text());assert ex['actual_exit_code']==ex['model_exit_code']==0 and ex['model_timed_out']is False and ex['error']is None
 rows=[json.loads(s)for s in(r/(stem+'.jsonl')).read_text().splitlines()]
 assert rows[0]==p['expected_identity']and rows[-1]==dict(event='complete',exit_code=0)
 assert dict(collections.Counter(s['event']for s in rows))==p['expected_event_counts']
 one=lambda name:next(s for s in rows if s['event']==name)
 assert one('input')['physical_ids']==json.loads((r/'tokens.json').read_text())[:2048]
 j=one('job');pt=one('walk_point');sample=one('sample')
 for k,value in [('prompt_tokens',2048),('prefill_tokens',2048),('cached_tokens',0),('output_tokens',1)]:assert j[k]==pt[k]==value,k
 assert j['output_ids']==p['output_witness'][0][:1]and j['finish']=='length'and j['prefill_calls']==j['decode_calls']==1
 assert j['prefill_scope']=='prepared_phase_elapsed'and pt['prefill_scope']=='core_sync_elapsed'and pt['restore_method']=='none'
 assert not any(j[k]for k in ['mtp_drafted_tokens','mtp_accepted_tokens','checkpoint_replayed_tokens','live_cached_tokens','ssd_cached_tokens','checkpoint_payload_bytes','checkpoint_capture_ns','checkpoint_restore_ns'])
 prep=sample['preparation'];assert prep['available']is True and prep['reader_owned_bytes']==5703936 and not any(prep[k]for k in ['tickets','io_outstanding','reader_output_bytes','io_failures'])
 log=r/(stem+'.log');loans=Q.review_log(log,p['expected_loan_events'])
 storage=[]
 for line in log.read_text().splitlines():
  if line.startswith('LIE_QWEN_ROW_STORAGE '):storage.append({k:int(v)for k,v in(s.split('=')for s in line.split()[1:])})
  assert not line.startswith(('LIE_ROW_BACKING_CREATE ','LIE_ROW_BACKING_REJECT '))
 assert storage==[dict(status=2,selected=0,reused=0,bytes=0,copy_ns=0,verify_ns=0,scratch_bytes=0,reader_status=0,close_status=0)]
 assert json.loads((r/(stem+'-storage.json')).read_text())==json.loads((r/'created-storage.json').read_text())==p['expected_source_storage']
 images=r/(stem+'-images');loaded=json.loads((images/'loaded-codeobjects.json').read_text());assert loaded['passed']is True and len(loaded['targets'])==2
 for role in ['parent','candidate']:
  expected=(r/('expected-'+role+'.hsaco')).read_bytes()
  assert sha(r/('expected-'+role+'.hsaco'))==p['loaded_images'][role]['sha256']
  storage=(images/('loaded-'+role+'-storage.hsaco')).read_bytes()
  target=next(t for t in loaded['targets']if t['name']==role)
  assert target['expected_prefix_bytes']==len(expected)and target['loaded_storage_bytes']==len(storage)
  assert len(expected)<=len(storage)<=67108864 and storage[:len(expected)]==expected
  assert (images/('expected-'+role+'.hsaco')).read_bytes()==expected
 return dict(case=p['cases'][index],candidate=bool(index),passed=True,performance_assessed=False,quality_assessed=False,original_model=True,loan_metadata=loans,actual_C17_loan_capture_verified=True,physical_prefix_and_native_first_output_checked=True,actual_complete_loaded_images_verified=True,direct_original_storage_unchanged=True)
def check(r,want):
 assert sha(r/'plan.json')==want;p=json.loads((r/'plan.json').read_text())
 assert p['schema']=='synapse-lie.output-loan-model-capture.v1'and p['cases']==['loan-control','loan-candidate']and p['performance_assessed']is False
 for name,digest in p['staged_sha256'].items():assert sha(r/name)==digest,name
 b=json.loads((r/'binding.json').read_text())
 assert b['passed']and b['identical_complete_GPU_fatbin']and b['no_GPU_readback_event_sync_or_new_allocation']and b['provider_archives_byte_identical']and b['all38_GPU_images_preserved']
 assert b['binary']['sha256']==p['staged_sha256']['fixture-bench']and b['hip_fatbin']['sha256']==p['hip_fatbin_sha256']
 return dict(passed=True,runs=[check_case(r,p,i)for i in range(2)],actual_original_model_frontiers=2,metadata_events=72,independent_C17_formatter_and_Python_reader=True,normal_default_changed=False,performance_assessed=False,quality_assessed=False,MTP_optimization_paused=True)
if __name__=='__main__':
 r=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
 try:out.update(check(r,want))
 except Exception as exc:out.update(error=repr(exc),traceback=traceback.format_exc())
 (r/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items()if k!='runs'}));raise SystemExit(0 if out['passed']else 1)
