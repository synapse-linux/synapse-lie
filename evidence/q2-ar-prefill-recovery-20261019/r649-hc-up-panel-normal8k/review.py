# SPDX-License-Identifier: MIT
"""Frozen original-Q8 SSM shared-model comparison against saved R509; canonical original walks and exact per-chunk dispatch."""
import collections,importlib.util,json,sys,traceback
from pathlib import Path
DEPTHS=list(range(2048,8193,2048))
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
W=module('retained_walk_gate',Path(__file__).with_name('walk-review.py'))
P=module('normal_trace_gate',Path(__file__).with_name('profile-review.py'))
sha=W.sha

def expected_specs():
 return [{'binary': 'qwen-control', 'candidate': False, 'maximum': 8192, 'measured': False, 'name': 'profile-control-8192', 'profiled': True, 'start': 8192, 'tg': 1, 'warmup': False}, {'binary': 'qwen-candidate', 'candidate': True, 'maximum': 8192, 'measured': False, 'name': 'profile-candidate-8192', 'profiled': True, 'start': 8192, 'tg': 1, 'warmup': False}, {'binary': 'qwen-control', 'candidate': False, 'maximum': 8192, 'measured': False, 'name': 'control-warmup', 'profiled': False, 'start': 2048, 'tg': 128, 'warmup': True}, {'binary': 'qwen-candidate', 'candidate': True, 'maximum': 8192, 'measured': False, 'name': 'candidate-warmup', 'profiled': False, 'start': 2048, 'tg': 128, 'warmup': True}, {'binary': 'qwen-control', 'candidate': False, 'maximum': 8192, 'measured': True, 'name': 'control-a', 'profiled': False, 'start': 2048, 'tg': 128, 'warmup': False}, {'binary': 'qwen-candidate', 'candidate': True, 'maximum': 8192, 'measured': True, 'name': 'candidate-a', 'profiled': False, 'start': 2048, 'tg': 128, 'warmup': False}, {'binary': 'qwen-candidate', 'candidate': True, 'maximum': 8192, 'measured': True, 'name': 'candidate-b', 'profiled': False, 'start': 2048, 'tg': 128, 'warmup': False}, {'binary': 'qwen-control', 'candidate': False, 'maximum': 8192, 'measured': True, 'name': 'control-b', 'profiled': False, 'start': 2048, 'tg': 128, 'warmup': False}]


def environment(index,p,r):
 s=expected_specs()[index];stem=str(index)+'-'+s['name']
 return dict(p['fixed_environment'],LIE_DIAG_SSM_Q8_BUFFER='0',LIE_DIAG_SSM_LDS_COLOUR='0',LC_ALL='C',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',LIE_QWEN_GDN_WINDOW8='0',LIE_BENCH_FORCE_SNAPSHOT='1',LIE_QWEN_PREFILL_SSM_SCHEDULE='0',LIE_QWEN_PREFILL_SSM_TILE128='0',LIE_DIAG_CODEOBJECT_DIRECTORY=str(r/(stem+'-images')),LIE_DIAG_IQ2_NARROW_COMMIT='0')

def command(r,index,p):
 s=expected_specs()[index];stem=str(index)+'-'+s['name'];v=json.loads((r/(stem+'-command.json')).read_text());argv=v['argv']
 assert v['candidate']is s['candidate']and v['same_binary']is False and v['profiled']is s['profiled']
 assert v['predeclared_process_warmup']is s['warmup']and v['performance_assessed']is s['measured']
 assert v['quality_assessed']is False and v['MTP_optimization_paused']is True
 if s['profiled']:
  assert argv[:7]==[p['profiler_path'],'--kernel-trace','--output-format','csv','--output-directory',str(r/(stem+'-profile')),'--'];argv=argv[7:]
 assert argv[0]==str(r/s['binary'])
 flags={'--model':p['model_path'],'--output':str(r/(stem+'.jsonl')),'--rope-scaling':'yarn2','--prefill-chunk':'2048','--users':'1','--warmups':'0','--kv-live-session-cache':'off','--suite':'corpus-walk-core','--tokens-file':str(r/'tokens.json'),'--ctx-alloc':'262273','--ctx-start':str(s['start']),'--ctx-max':str(s['maximum']),'--step-incr':'2048','--gen-tokens':str(s['tg']),'--repetitions':'1','--kv-cache-ram-mb':'0','--restore':'auto'}
 assert len(argv)==2*len(flags)+2 and argv.count('--ignore-eos')==1 and '--mtp'not in argv
 for flag,value in flags.items():assert argv.count(flag)==1 and argv[argv.index(flag)+1]==value,flag
 assert v['env_delta']==environment(index,p,r)
 assert not any(k in v['env_delta']for k in ['LIE_DIAG_IQ2_FEATURE_LONG_CONTEXT','LIE_DIAG_IQ2_FEATURE_WIDE','LIE_DIAG_IQ2_DIRECT_COMMIT','LIE_QWEN_PLE_CONTEXT_RETENTION','LIE_DIAG_INDEXER_FLOAT_CARRY','LIE_DIAG_HC_REGISTER_EVEN','LIE_DIAG_HC_UP_PANEL'])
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
 roles=p['loaded_image_scope_by_arm']['ON'if spec['candidate']else'OFF']
 sources=p['loaded_image_sources_by_arm']['ON'if spec['candidate']else'OFF']
 assert p['loaded_image_scope_by_arm']=={'OFF':['parent','candidate'],'ON':['parent','candidate','carry']}
 assert loaded['passed']is True and type(loaded['memory_objects_observed'])is int and loaded['memory_objects_observed']>0
 assert[t['name']for t in loaded['targets']]==roles
 for role in roles:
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
 if 'carry'not in roles:assert not(image/'expected-carry.hsaco').exists()and not(image/'loaded-carry-storage.hsaco').exists()
 hc=hc_preparation(r,stem,spec,p)
 return dict(direct_original=True,hc_preparation=hc,zero_payload_copies=True,reader_unchanged=True,storage=inspected,loaded_images=loaded,actual_image_roles=roles,required_module_sources=sources,complete_loaded_module_inventory_proven=False,private_OFF_module_residency_proven=False)

def hc_preparation(r,stem,spec,p):
 rows=[json.loads(line.removeprefix('LIE_HC_UP_PANEL_MODEL '))for line in(r/(stem+'.log')).read_text().splitlines()if line.startswith('LIE_HC_UP_PANEL_MODEL ')]
 inventory=json.loads((r/(stem+'-hc-inventory.json')).read_text())
 assert inventory==json.loads((r/'expected-hc-inventory.json').read_text())==p['expected_hc_inventory']
 assert inventory['actual_source_slots']==96 and inventory['mirror_bytes']==629145600
 if not spec['candidate']:
  assert rows==[],'Normal R627 must not contain an HC mirror preparation hook'
  return dict(actual_source_inventory=inventory,model_preparation=None,HC_mirror_bytes=0,HC_pack_calls=0,
   model_load_latency_assessed=False)
 assert len(rows)==1 and rows[0]['state']=='ready','Automatic HC mirrors not prepared'
 q=rows[0];assert q['consumer']=='panel'
 assert q['slots']==q['pack_calls']==96 and q['mirror_bytes']==629145600
 assert q['preparation_time_valid']is True and type(q['preparation_ns'])is int and q['preparation_ns']>0
 for k in ['future_session_bytes','reserve_bytes','observed_available_bytes']:
  assert type(q[k])is int and q[k]>0
 assert type(q['deferred_scratch_bytes'])is int and q['deferred_scratch_bytes']>=0
 return dict(actual_source_inventory=inventory,model_preparation=q,HC_mirror_bytes=629145600,HC_pack_calls=96,
  model_load_latency_assessed=False)

def check_case(r,index,p):
 s=expected_specs()[index];assert not s['profiled'];command(r,index,p);stem=str(index)+'-'+s['name']
 saved=json.loads((r/'reference-frontiers.json').read_text());assert[x['context']for x in saved['points']]==list(range(2048,8193,2048))
 if index==2:witness=[x['native_output_ids']for x in saved['points']]
 else:witness=[x['native_output_ids']for x in check_case(r,2,p)['points']]
 q=dict(p,depths=DEPTHS)
 points=W.walk(r,stem,q,witness)
 return dict(case=s['name'],candidate=s['candidate'],points=points,policy=storage_images(r,index,p),performance_assessed=s['measured'],predeclared_process_warmup=s['warmup'])

def profile_check(r,index,p):
 s=expected_specs()[index];assert s['profiled'];command(r,index,p);stem=str(index)+'-'+s['name']
 rows=[json.loads(x)for x in(r/(stem+'.jsonl')).read_text().splitlines()];assert rows[-1]==dict(event='complete',exit_code=0)
 depth=s['start'];ident=dict(p['expected_identity'],ctx_start=depth,ctx_max=depth,frontier_count=1,output_limit=1)
 assert rows[0]==ident
 jobs=[x for x in rows if x['event']=='job'];points=[x for x in rows if x['event']=='walk_point'];inputs=[x for x in rows if x['event']=='input']
 assert len(jobs)==len(points)==len(inputs)==1
 tokens=json.loads((r/'tokens.json').read_text());assert inputs[0]['physical_ids']==tokens[:depth]
 j=jobs[0];assert j['prompt_tokens']==j['prefill_tokens']==depth and j['cached_tokens']==0
 assert j['output_tokens']==1 and len(j['output_ids'])==1 and type(j['output_ids'][0])is int and 0<=j['output_ids'][0]<248320 and j['finish']=='length'
 if depth==2048:assert j['output_ids']==p['output_witness'][0][:1]
 elif s['candidate']:assert j['output_ids']==profile_check(r,index-1,p)['output_ids']
 assert not any(j[k]for k in ('mtp_drafted_tokens','mtp_accepted_tokens','checkpoint_replayed_tokens','live_cached_tokens','ssd_cached_tokens'))
 for k in ['prefill_ns','decode_ns']:assert type(points[0][k])is int and points[0][k]>0
 paths=list((r/(stem+'-profile')).rglob('*_kernel_trace.csv'));assert len(paths)==1
 proof=P.trace_check(paths[0],s['candidate'],p,depth);proof['path']=str(paths[0].relative_to(r));proof['case']=s['name'];proof['output_ids']=j['output_ids'];proof['policy']=storage_images(r,index,p)
 return proof


def timing_ledger(control, candidate, p):
 return P.compare_profiles(control,candidate)

def rates(runs):
 measured=[x for x in runs if x['performance_assessed']];assert len(measured)==4
 assert[x['case']for x in measured]==['control-a','candidate-a','candidate-b','control-b']
 result=[]
 for i,n in enumerate(DEPTHS):
  arms={v:[x['points'][i]for x in measured if x['candidate']is v]for v in [False,True]}
  row=dict(context=n,control={},candidate={})
  for v,points in arms.items():
   assert len(points)==2
   for label,key,tokens in [('PP','prefill_ns',2048),('AR','decode_ns',128)]:row['candidate'if v else'control'][label]=len(points)*tokens*1e9/sum(x[key]for x in points)
  for label,key in [('PP','prefill_ns'),('AR','decode_ns')]:
   row[label+'_delta_percent']=(row['candidate'][label]/row['control'][label]-1)*100
   pairs=[(next(x for x in measured if x['case']=='control-'+s)['points'][i][key],next(x for x in measured if x['case']=='candidate-'+s)['points'][i][key])for s in ['a','b']]
   row[label+'_positive_pairs']=sum(b<a for a,b in pairs)
  result.append(row)
 return result

def check(r,want):
 assert sha(r/'plan.json')==want;p=json.loads((r/'plan.json').read_text())
 assert p['schema']=='synapse-lie.hc-up-panel-normal8k.v1'and p['case_specs']==expected_specs()
 assert p['cases']==[s['name']for s in expected_specs()]and p['candidate_is_normal_default']is True
 for n,d in p['staged_sha256'].items():assert sha(r/n)==d,n
 b=json.loads((r/'binding.json').read_text())
 assert b['passed'] and b['shared_frontends'] and b['C17_phase_owner']
 assert b['accepted_full_GPU_images_exact'] and b['actual_host_call_chain_built']
 assert b['build_receipt_sha256']==p['build_receipt_sha256']
 assert b['binary_sha256_by_arm']=={'OFF':p['control_binary_sha256'],'ON':p['candidate_binary_sha256']}
 assert p['staged_sha256']['qwen-control']==p['control_binary_sha256']
 assert p['staged_sha256']['qwen-candidate']==p['candidate_binary_sha256']
 assert not b['new_precision_narrowing'] and not b['new_quantization']
 assert p['same_binary']is False and p['same_executable_path']is False and p['normal_default_changed']is False
 assert p['variant_environment_by_arm']=={'OFF':None,'ON':None} and p['profile_depths']==[8192]
 for k in ['native_hc_kernels','candidate_hc_kernels','pack_kernel','expected_image']:assert p[k]==b[k]
 profiles=[profile_check(r,i,p)for i in [0,1]]
 runs=[check_case(r,i,p)for i in range(2,8)]
 preparations=[x['policy']['hc_preparation']['model_preparation']for x in profiles+runs if x['candidate']]
 for k in ['slots','pack_calls','mirror_bytes','future_session_bytes','deferred_scratch_bytes','reserve_bytes']:
  assert len({x[k]for x in preparations})==1,k
 for v in profiles:assert v['output_ids']==runs[0]['points'][v['depth']//2048-1]['native_output_ids'][:1]
 return dict(passed=True,runs=runs,profiles=profiles,points=rates(runs),profile_ledgers=[timing_ledger(*profiles,p)],
  actual_original_model_frontiers=26,measured_frontiers=16,predeclared_warmup_frontiers=8,diagnostic_frontiers=2,
  all_physical_prefixes_and_full_native_outputs_checked=True,actual_HC_panel_launches_verified=True,
  unchanged_other_dispatch_geometry_verified=True,loaded_selected_whole_images_verified=True,
  normal_default_changed=False,quality_assessed=False,MTP_optimization_paused=True,excluded_samples=0,ABBA=True)

if __name__=='__main__':
 r=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
 try:out.update(check(r,want))
 except Exception as exc:out.update(error=repr(exc),traceback=traceback.format_exc())
 (r/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items()if k not in ['runs','profiles','profile_ledgers']}));raise SystemExit(0 if out['passed']else 1)
