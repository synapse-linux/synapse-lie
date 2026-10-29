# SPDX-License-Identifier: MIT
def storage_images(r,index,p):
 s=expected_specs()[index];stem=str(index)+'-'+s['name'];storage=[];panels=[]
 for line in(r/(stem+'.log')).open():
  if line.startswith('LIE_QWEN_ROW_STORAGE '):storage.append({k:int(v)for k,v in(item.split('=')for item in line.split()[1:])})
  if line.startswith('LIE_Q2_PANEL_MODEL '):panels.append(json.loads(line.removeprefix('LIE_Q2_PANEL_MODEL ')))
  assert not line.startswith(('LIE_ROW_BACKING_CREATE ','LIE_ROW_BACKING_REJECT '))
 assert storage==[dict(status=2,selected=0,reused=0,bytes=0,copy_ns=0,verify_ns=0,scratch_bytes=0,reader_status=0,close_status=0)]
 assert len(panels)==1;panel=panels[0]
 if s['resident']:
  assert panel['state']=='ready'and panel['consumer']==('panel'if s['candidate']else'native')
  assert panel['slots']==panel['pack_calls']==p['slots']==48
  assert panel['mirror_bytes']==p['mirror_bytes']==15854469120
  assert panel['preparation_time_valid']is True and type(panel['preparation_ns'])is int and panel['preparation_ns']>0
  for k in ['future_session_bytes','reserve_bytes','observed_available_bytes']:assert type(panel[k])is int and panel[k]>0
  assert type(panel['deferred_scratch_bytes'])is int and panel['deferred_scratch_bytes']>=0
  assert sum(panel[k]for k in ['mirror_bytes','future_session_bytes','reserve_bytes','deferred_scratch_bytes'])<=panel['observed_available_bytes']
 else:assert panel==dict(state='native',reason='disabled')
 inspected=json.loads((r/(stem+'-storage.json')).read_text())
 assert inspected==json.loads((r/'created-storage.json').read_text())==p['expected_source_storage']
 assert inspected['passed']and inspected['source_stat']==p['model_assets']['qwen']['stat']
 assert inspected['path']==p['model_path']and inspected['source_bytes']==inspected['unencoded_coverage_bytes']==102400491520 and inspected['source_offset']==44806635520
 image=r/(stem+'-images');loaded=json.loads((image/'loaded-codeobjects.json').read_text())
 assert loaded['passed']is True and type(loaded['memory_objects_observed'])is int and loaded['memory_objects_observed']>0
 assert[t['name']for t in loaded['targets']]==['parent','candidate']
 for role in ['parent','candidate']:
  source=p['loaded_image_sources_by_mode'][s['mode']][role];expected=(r/('expected-'+source+'.hsaco')).read_bytes()
  assert sha(r/('expected-'+source+'.hsaco'))==p['expected_image'][source]['sha256']
  assert(image/('expected-'+role+'.hsaco')).read_bytes()==expected
  assert(image/('loaded-'+role+'-storage.hsaco')).read_bytes()==expected
  target=next(t for t in loaded['targets']if t['name']==role)
  assert target['expected_prefix_bytes']==target['loaded_storage_bytes']==len(expected)
 ready=[json.loads(line)for line in(r/(stem+'.jsonl')).read_text().splitlines()if '"event":"core_ready"'in line.replace(' ', '')]
 assert len(ready)==1 and type(ready[0]['load_to_ready_ns'])is int and ready[0]['load_to_ready_ns']>0
 return dict(direct_original=True,zero_payload_copies=True,reader_unchanged=True,storage=inspected,panel_preparation=panel,load_to_ready_ns=ready[0]['load_to_ready_ns'],loaded_images=loaded,actual_image_roles=['parent','candidate'],complete_loaded_module_inventory_proven=False)

def check_case(r,index,p):
 s=expected_specs()[index];assert not s['profiled'];command(r,index,p);stem=str(index)+'-'+s['name']
 saved=json.loads((r/'reference-frontiers.json').read_text());assert[x['context']for x in saved['points']]==DEPTHS
 witness=[x['native_output_ids']for x in saved['points']]if index==3 else[x['native_output_ids']for x in check_case(r,3,p)['points']]
 points=W.walk(r,stem,dict(p,depths=DEPTHS),witness)
 return dict(case=s['name'],mode=s['mode'],candidate=s['candidate'],points=points,policy=storage_images(r,index,p),performance_assessed=s['measured'],predeclared_process_warmup=s['warmup'])

def profile_check(r,index,p):
 s=expected_specs()[index];assert s['profiled'];command(r,index,p);stem=str(index)+'-'+s['name']
 rows=[json.loads(x)for x in(r/(stem+'.jsonl')).read_text().splitlines()]
 assert rows[-1]==dict(event='complete',exit_code=0)
 counts=collections.Counter(x['event']for x in rows)
 assert dict(counts)=={k:1 if k in ['input','job','walk_point','sample']else v for k,v in p['expected_event_counts'].items()}
 depth=s['start'];assert rows[0]==dict(p['expected_identity'],ctx_start=depth,ctx_max=depth,frontier_count=1,output_limit=1)
 jobs=[x for x in rows if x['event']=='job'];points=[x for x in rows if x['event']=='walk_point'];inputs=[x for x in rows if x['event']=='input']
 assert len(jobs)==len(points)==len(inputs)==1
 assert inputs[0]['physical_ids']==json.loads((r/'tokens.json').read_text())[:depth]
 j=jobs[0];assert j['prompt_tokens']==j['prefill_tokens']==depth and j['cached_tokens']==0
 assert j['output_tokens']==1 and len(j['output_ids'])==1 and type(j['output_ids'][0])is int and 0<=j['output_ids'][0]<248320 and j['finish']=='length'
 if index:assert j['output_ids']==profile_check(r,0,p)['output_ids']
 assert not any(j[k]for k in ['mtp_drafted_tokens','mtp_accepted_tokens','checkpoint_replayed_tokens','live_cached_tokens','ssd_cached_tokens'])
 for k in ['prefill_ns','decode_ns']:assert type(points[0][k])is int and points[0][k]>0
 paths=list((r/(stem+'-profile')).rglob('*_kernel_trace.csv'));assert len(paths)==1
 proof=P.trace_check(paths[0],s['mode'],p,depth);proof.update(path=str(paths[0].relative_to(r)),case=s['name'],output_ids=j['output_ids'],policy=storage_images(r,index,p))
 return proof

def rates(runs):
 measured=[x for x in runs if x['performance_assessed']]
 assert[x['mode']for x in measured]==[s['mode']for s in expected_specs()if s['measured']]
 result=[]
 for i,n in enumerate(DEPTHS):
  row=dict(context=n,states={})
  for mode in ['baseline','resident-native','resident-panel']:
   points=[x['points'][i]for x in measured if x['mode']==mode];assert len(points)==6
   row['states'][mode]={label:len(points)*tokens*1e9/sum(x[key]for x in points)for label,key,tokens in [('PP','prefill_ns',2048),('AR','decode_ns',128)]}
  row['comparisons']={}
  for a,b in [('baseline','resident-native'),('resident-native','resident-panel'),('baseline','resident-panel')]:
   key=a+'->'+b;out={label+'_delta_percent':(row['states'][b][label]/row['states'][a][label]-1)*100 for label in ['PP','AR']}
   for label,field in [('PP','prefill_ns'),('AR','decode_ns')]:
    out[label+'_positive_pairs']=sum(next(x for x in measured if x['case']==b+'-e'+str(epoch)+'-'+suffix)['points'][i][field]<next(x for x in measured if x['case']==a+'-e'+str(epoch)+'-'+suffix)['points'][i][field]for epoch in range(3)for suffix in ['a','b'])
   row['comparisons'][key]=out
  result.append(row)
 return result

def check(r,want):
 assert sha(r/'plan.json')==want;p=json.loads((r/'plan.json').read_text())
 assert p['schema']=='synapse-lie.q2-panel-residency8k.v1'and p['case_specs']==expected_specs()
 assert p['cases']==[s['name']for s in expected_specs()]and p['candidate_is_normal_default']is False
 for n,d in p['staged_sha256'].items():assert sha(r/n)==d,n
 b=json.loads((r/'binding.json').read_text())
 assert b['passed']and b['shared_frontends']and b['private_model_caller_bound']and b['matched_prepared_native_control']
 assert b['all36_parent_GPU_images_byte_exact']and b['numerical_or_shader_rebuilds']==0
 assert b['build_receipt_sha256']==p['build_receipt_sha256']
 assert b['binary_sha256']==p['control_binary_sha256']==p['candidate_binary_sha256']==p['staged_sha256']['qwen-control']==p['staged_sha256']['qwen-candidate']
 assert not b['new_precision_narrowing']and not b['new_quantization']
 assert p['same_binary']is True and p['same_executable_path']is True and p['normal_default_changed']is False
 assert p['mode_environment']=={'baseline':'0','resident-native':'prepared-native','resident-panel':'1'}
 assert p['profile_depths']==[8192]and p['selector']=='LIE_DIAG_Q2_WEIGHT_PANEL'
 for k in ['graph_symbols','kernel_names','expected_image','slots','mirror_bytes']:assert p[k]==b[k]
 profiles=[profile_check(r,i,p)for i in range(3)];runs=[check_case(r,i,p)for i in range(3,24)]
 for v in profiles:assert v['output_ids']==runs[0]['points'][-1]['native_output_ids'][:1]
 ledgers=[P.compare_profiles(profiles[a],profiles[b])for a,b in [(0,1),(1,2),(0,2)]]
 return dict(passed=True,runs=runs,profiles=profiles,points=rates(runs),profile_ledgers=ledgers,actual_original_model_frontiers=87,measured_frontiers=72,predeclared_warmup_frontiers=12,diagnostic_frontiers=3,
  all_physical_prefixes_and_full_native_outputs_checked=True,actual_three_state_pack_and_consumer_launches_verified=True,unchanged_other_dispatch_geometry_verified=True,loaded_selected_whole_images_verified=True,
  normal_default_changed=False,quality_assessed=False,MTP_optimization_paused=True,excluded_samples=0,balanced_palindromic_cycles=3,measured_samples_per_state=6)
