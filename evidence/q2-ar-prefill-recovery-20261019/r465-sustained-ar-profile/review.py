# SPDX-License-Identifier: MIT
"""Frozen sustained-AR profile review; no throughput or quality claim."""
import collections,importlib.util,json,sys,traceback
from pathlib import Path
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
W=module('retained_walk_gate',Path(__file__).with_name('walk-review.py'))
P=module('sustained_trace_gate',Path(__file__).with_name('profile-review.py'))
sha=W.sha

def expected_specs():
 return [dict(name='profile-'+('candidate'if on else'control')+'-'+str(depth),
  candidate=on,binary='qwen-candidate'if on else'qwen-control',profiled=True,
  start=depth,maximum=depth,tg=128,warmup=False,measured=False)
  for depth in [8192,260096]for on in [False,True]]
def environment(index,p,r):
 s=expected_specs()[index];stem=str(index)+'-'+s['name']
 return dict(p['fixed_environment'],LIE_DIAG_HC_DOWN_FIXED_SURFACE='1'if s['candidate']else'0',LC_ALL='C',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LIE_QWEN_GDN_WINDOW8='0',LIE_BENCH_FORCE_SNAPSHOT='1',LIE_QWEN_PREFILL_SSM_SCHEDULE='0',LIE_QWEN_PREFILL_SSM_TILE128='0',LIE_DIAG_CODEOBJECT_DIRECTORY=str(r/(stem+'-images')),LIE_DIAG_IQ2_NARROW_COMMIT='0')

def command(r,index,p):
 s=expected_specs()[index];stem=str(index)+'-'+s['name'];v=json.loads((r/(stem+'-command.json')).read_text());argv=v['argv']
 assert v['candidate']is s['candidate']and v['same_binary']is True and v['profiled']is s['profiled']
 assert v['predeclared_process_warmup']is s['warmup']and v['performance_assessed']is s['measured']
 assert v['quality_assessed']is False and v['MTP_optimization_paused']is True
 if s['profiled']:
  assert argv[:7]==[p['profiler_path'],'--kernel-trace','--output-format','csv','--output-directory',str(r/(stem+'-profile')),'--'];argv=argv[7:]
 assert argv[0]==str(r/s['binary'])
 flags={'--model':p['model_path'],'--output':str(r/(stem+'.jsonl')),'--rope-scaling':'yarn2','--prefill-chunk':'2048','--users':'1','--warmups':'0','--kv-live-session-cache':'off','--suite':'corpus-walk-core','--tokens-file':str(r/'tokens.json'),'--ctx-alloc':'262273','--ctx-start':str(s['start']),'--ctx-max':str(s['maximum']),'--step-incr':'2048','--gen-tokens':str(s['tg']),'--repetitions':'1','--kv-cache-ram-mb':'0','--restore':'auto'}
 assert len(argv)==2*len(flags)+2 and argv.count('--ignore-eos')==1 and '--mtp'not in argv
 for flag,value in flags.items():assert argv.count(flag)==1 and argv[argv.index(flag)+1]==value,flag
 assert v['env_delta']==environment(index,p,r)
 assert not any(k in v['env_delta']for k in ['LIE_DIAG_IQ2_FEATURE_LONG_CONTEXT','LIE_DIAG_IQ2_FEATURE_WIDE','LIE_DIAG_IQ2_DIRECT_COMMIT','LIE_QWEN_PLE_CONTEXT_RETENTION','LIE_DIAG_INDEXER_FLOAT_CARRY','LIE_DIAG_HC_REGISTER_EVEN'])
 ex=json.loads((r/(stem+'-exit.json')).read_text());assert ex['actual_exit_code']==ex['model_exit_code']==0 and ex['model_timed_out']is False and ex['error']is None
 return v

def storage_images(r,index,p):
 spec=expected_specs()[index];stem=str(index)+'-'+spec['name'];records=[]
 for line in(r/(stem+'.log')).open():
  if line.startswith('LIE_QWEN_ROW_STORAGE '):records.append({k:int(v)for k,v in(item.split('=')for item in line.split()[1:])})
  assert not line.startswith(('LIE_ROW_BACKING_CREATE ','LIE_ROW_BACKING_REJECT '))
 assert records==[dict(status=2,selected=0,reused=0,bytes=0,copy_ns=0,verify_ns=0,scratch_bytes=0,reader_status=0,close_status=0)]
 inspected=json.loads((r/(stem+'-storage.json')).read_text())
 assert inspected==json.loads((r/'created-storage.json').read_text())==p['expected_source_storage']
 assert inspected['passed']and inspected['source_stat']==p['model_assets']['qwen']['stat']
 assert inspected['path']==p['model_path']and inspected['unencoded_coverage_bytes']==102400491520
 assert inspected['source_offset']==44806635520 and inspected['source_bytes']==102400491520
 image=r/(stem+'-images')
 loaded=json.loads((image/'loaded-codeobjects.json').read_text())
 roles=['parent','candidate']
 sources=p['loaded_image_sources_by_arm']['ON'if spec['candidate']else'OFF']
 assert p['loaded_image_scope_by_arm']=={'OFF':['parent','candidate'],'ON':['parent','candidate']}
 assert loaded['passed']is True and type(loaded['memory_objects_observed'])is int and loaded['memory_objects_observed']>0
 assert[t['name']for t in loaded['targets']]==roles
 for role in ['parent','candidate']:
  selected=sources[role]
  expected=(r/('expected-'+selected+'.hsaco')).read_bytes()
  assert sha(r/('expected-'+selected+'.hsaco'))==p['expected_image'][selected]['sha256']
  assert(image/('expected-'+role+'.hsaco')).read_bytes()==expected
  observed=image/('loaded-'+role+'-storage.hsaco')
  if role in roles:
   assert observed.read_bytes()==expected
   target=next(t for t in loaded['targets']if t['name']==role)
   assert target['expected_prefix_bytes']==target['loaded_storage_bytes']==len(expected)
  else:assert not observed.exists()
 return dict(direct_original=True,zero_payload_copies=True,reader_unchanged=True,storage=inspected,loaded_images=loaded,actual_image_roles=roles,required_module_sources=sources,complete_loaded_module_inventory_proven=False,private_OFF_module_residency_proven=False)


def profile_check(r,index,p):
 s=expected_specs()[index];command(r,index,p);stem=str(index)+'-'+s['name'];depth=s['start']
 rows=[json.loads(x)for x in(r/(stem+'.jsonl')).read_text().splitlines()]
 assert rows[-1]==dict(event='complete',exit_code=0)
 assert dict(collections.Counter(x['event']for x in rows))==p['expected_event_counts']
 assert rows[0]==dict(p['expected_identity'],ctx_start=depth,ctx_max=depth,frontier_count=1,output_limit=128)
 jobs=[x for x in rows if x['event']=='job'];points=[x for x in rows if x['event']=='walk_point']
 inputs=[x for x in rows if x['event']=='input'];samples=[x for x in rows if x['event']=='sample']
 assert len(jobs)==len(points)==len(inputs)==len(samples)==1
 tokens=json.loads((r/'tokens.json').read_text());assert inputs[0]['physical_ids']==tokens[:depth]
 j,pt=jobs[0],points[0]
 assert j['prompt_tokens']==pt['prompt_tokens']==j['prefill_tokens']==pt['prefill_tokens']==depth
 assert j['cached_tokens']==pt['cached_tokens']==0
 assert j['output_tokens']==pt['output_tokens']==128 and j['finish']=='length'
 assert j['prefill_calls']==depth//2048 and j['decode_calls']==128 and j['max_decode_output_tokens']==1
 assert len(j['output_ids'])==128 and all(type(x)is int and 0<=x<248320 for x in j['output_ids'])
 witness=json.loads((r/'reference-frontiers.json').read_text())['points'][depth//2048-1]
 assert witness['context']==depth and j['output_ids']==witness['native_output_ids']
 assert not any(j[k]for k in ['mtp_drafted_tokens','mtp_accepted_tokens','checkpoint_replayed_tokens',
  'checkpoint_capture_ns','checkpoint_restore_ns','checkpoint_payload_bytes','live_cached_tokens','ssd_cached_tokens'])
 assert pt['restore_method']=='none'and not pt['replayed_tokens']
 for key in ['prefill_ns','decode_ns']:
  assert type(pt[key])is int and pt[key]>0 and j['checkpoint_'+key]==pt[key]
 assert j['total_ns']>=pt['prefill_ns']+pt['decode_ns']
 prep=samples[0]['preparation'];assert prep['available']and prep['timing_valid']
 assert all(prep[k]==0 for k in ['tickets','io_outstanding','reader_output_bytes','io_failures'])
 assert prep['reader_owned_bytes']==5703936
 traces=list((r/(stem+'-profile')).rglob('*_kernel_trace.csv'));assert len(traces)==1
 proof=P.trace_check(traces[0],s['candidate'],p,depth)
 proof.update(path=str(traces[0].relative_to(r)),case=s['name'],output_ids=j['output_ids'],
  policy=storage_images(r,index,p),model_decode_ns=j['decode_ns'],core_decode_ns=pt['decode_ns'],
  model_prefill_ns=j['prefill_ns'],core_prefill_ns=pt['prefill_ns'],queue_ns=j['queue_ns'])
 return proof


def check(r,want):
 assert sha(r/'plan.json')==want;p=json.loads((r/'plan.json').read_text())
 assert p['schema']=='synapse-lie.sustained-ar-profile.v1'
 assert p['case_specs']==expected_specs()and p['cases']==[s['name']for s in expected_specs()]
 for name,digest in p['staged_sha256'].items():assert sha(r/name)==digest,name
 b=json.loads((r/'binding.json').read_text())
 assert b['passed']and b['all_35_parent_GPU_images_exact']and b['private_function_and_full_metadata_exact_R456']
 assert b['added_private_GPU_images']==1 and b['total_GPU_images']==36
 assert b['shared_bench_server_capture_GPU_image']and b['normal_parent_source_exact']and b['normal_header_exact']
 assert b['source_delta_is_one_shared_entry_edit']and b['one_existing_immutable_phase_scope']
 assert b['new_precision_narrowing']is False and b['new_quantization']is False
 assert b['build_receipt_sha256']==p['build_receipt_sha256']
 assert b['control_binary_sha256']==b['candidate_binary_sha256']==p['control_binary_sha256']==p['candidate_binary_sha256']
 assert p['staged_sha256']['qwen-control']==p['staged_sha256']['qwen-candidate']==p['control_binary_sha256']
 assert p['same_binary']is True and p['normal_default_changed']is False
 assert p['profile_depths']==[8192,260096]and p['profile_tg']==128
 assert p['fixed_surface_environment_by_arm']=={'OFF':'0','ON':'1'}
 assert p['loaded_image_sources_by_arm']=={'OFF':{'parent':'parent','candidate':'parent'},'ON':{'parent':'candidate','candidate':'candidate'}}
 for key in ['native_hc_kernel','candidate_hc_kernel','expected_image']:assert p[key]==b[key]
 profiles=[profile_check(r,i,p)for i in range(4)]
 ledgers=[P.compare_profiles(profiles[i],profiles[i+1])for i in [0,2]]
 return dict(passed=True,profiles=profiles,profile_ledgers=ledgers,
  actual_original_model_frontiers=4,actual_profiled_AR_steps=512,
  all_physical_prefixes_and_full_native_outputs_checked=True,
  unchanged_other_dispatch_geometry_verified=True,loaded_selected_whole_images_verified=True,
  normal_default_changed=False,quality_assessed=False,performance_assessed=False,
  MTP_optimization_paused=True,excluded_samples=0,graph_API_or_replay_route_proven=False,
  historical_254K_stall_cause_identified=False)


if __name__=='__main__':
 r=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
 try:out.update(check(r,want))
 except Exception as exc:out.update(error=repr(exc),traceback=traceback.format_exc())
 (r/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps({k:v for k,v in out.items()if k not in ['profiles','profile_ledgers']}))
 raise SystemExit(0 if out['passed']else 1)
