# SPDX-License-Identifier: MIT
"""Final candidate gates; existing FP64 oracle and phase-rate math stay exact."""
import hashlib,importlib.util,json,csv,re
from pathlib import Path
import sys
read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def module(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def projection_shape(row):
 assert 'F32StackTile32K32Kernel'in row['Kernel_Name']
 assert int(row['End_Timestamp'])>int(row['Start_Timestamp'])>=0
 assert tuple(int(row[k])for k in ('Workgroup_Size_X','Workgroup_Size_Y','Workgroup_Size_Z','Grid_Size_Y','Grid_Size_Z','LDS_Block_Size','Scratch_Size'))==(256,1,1,64,1,8704,0)
 m=96 if int(row['Grid_Size_X'])==768 else 513 if int(row['Grid_Size_X'])==4352 else 0
 assert m and(re.search(r'F32StackTile32K32Kernel<'+str(m)+r'[uU]?>',row['Kernel_Name'])or('ILj'+str(m)+'E')in row['Kernel_Name'])
 return m

def numerical_saved(root,p):
 oracle=module('unchanged_F32_array_oracle',root/'array-review.py')
 run=read(root/'numerical-result.json');assert run['passed']and len(run['commands'])==2
 originals=read(root/'inputs/inputs.json');assert originals['passed']and originals['original_tensor_payload_bytes_read']==6236160
 assert not originals['value_conversion']and not originals['full_model_hash']
 records=[];total=exact=refusals=0
 for i,role in enumerate(('router','alpha-beta')):
  m=513 if i==0 else 96;stem=f'array-{i}-{role}';path=root/'inputs'/(role+'.original-f32.bin')
  pin=next(x for x in originals['stacks']if x['role']==role);assert sha(path)==pin['sha256']
  weights=oracle.values(path,'f',m*2560)
  logs=[json.loads(x)for x in(root/(stem+'.jsonl')).read_text().splitlines()]
  assert len(logs)==4 and logs[-1]==dict(original_F32_fixture_passed=True,epochs=3,body_calls=2,model_inference=False,timing_qualified=False)
  assert run['commands'][i]['actual_exit_code']==0 and not run['commands'][i]['timed_out']
  for epoch in range(3):
   row=logs[epoch];assert (row['epoch'],row['m'],row['k'],row['rows'],row['route'])==(epoch,m,2560,2048,5)
   assert row['numerics_passed']and row['guards']and row['full_arrays_retained']and row['mismatches']==row['nonfinite']==0
   output=root/f'{stem}-epoch{epoch}-output-with-guards.f32';refpath=root/f'{stem}-epoch{epoch}-reference.f64'
   actual=oracle.values(output,'f',2048*m+32);saved=oracle.values(refpath,'d',2048*m)
   reference,absolute,terms=oracle.oracle(weights,m,2048,epoch)
   maximum=oracle.check_array(actual,saved,reference,absolute,terms,exact=epoch!=1)
   if i==0:
    for position,value in [(16,float('nan')),(0,0.0),(16,oracle.f32(actual[16]+1))]:
     corrupt=oracle.array('f',actual);corrupt[position]=value
     try:oracle.check_array(corrupt,saved,reference,absolute,terms,exact=epoch!=1)
     except AssertionError:refusals+=1
     else:raise AssertionError('Saved-array corruption accepted')
   total+=2048*m;exact+=2048*m if epoch!=1 else 0
   records.append(dict(role=role,epoch=epoch,outputs=2048*m,maximum_absolute_error=maximum,output_sha256=sha(output),reference_sha256=sha(refpath)))
  paths=list((root/(stem+'-trace')).rglob('*kernel_trace.csv'));assert len(paths)==1
  trace=paths[0]
  with trace.open()as f:rows=list(csv.DictReader(f))
  target=[x for x in rows if 'F32StackTile32K32Kernel'in x['Kernel_Name']]
  assert len(target)==3
  assert all(projection_shape(x)==m for x in target)

 assert total==3741696 and exact==2494464 and refusals==9
 return dict(passed=True,cases=2,epochs=6,outputs_checked=total,exact_basis_outputs=exact,actual_corruptions_refused=refusals,arrays=records,oracle_unmodified=True)

def numerical(root,p):
 saved=Path(p['saved_numerical']['root'])
 for name,pin in p['saved_numerical']['artifact_hashes'].items():assert sha(saved/name)==pin,name
 result=numerical_saved(saved,p)
 result.update(saved_R906_arrays_reused_without_GPU_rerun=True,original_failed_scope_preserved=True,
  LDS_declared_bytes=8448,LDS_dispatch_allocation_bytes=8704)
 return result

def profile(root,p,index):
 mode=('ar','mtp')[index];stem='profile-'+mode
 s=read(root/(stem+'-exit.json'));assert s['actual_exit_code']==0 and not s['timed_out']and s['error']is None
 events=[json.loads(x)for x in(root/(stem+'.jsonl')).read_text().splitlines()]
 guard=module('unchanged_8K_event_guard',root/'q8-weight-hint-normal-model-gates.py')
 host=guard.host_events(events,mtp=mode=='mtp',expected_identity=p['profile_identity'][mode],expected_physical_ids=read(root/'tokens.json')[:8192],expected_input_sha256=p['profile_input_sha256'])
 image=module('unchanged_whole_HSA_image_guard',root/'image-review.py');expected=(root/'expected-candidate.hsaco').read_bytes()
 image.loaded_small(root/(stem+'-images'),expected)
 paths=list((root/(stem+'-trace')).rglob('*kernel_trace.csv'));assert len(paths)==1
 path=paths[0]
 with path.open()as f:rows=list(csv.DictReader(f))
 counts={96:0,513:0}
 for x in rows:
  if 'F32StackTile32K32Kernel'not in x['Kernel_Name']:continue
  m=projection_shape(x)
  counts[m]+=1
 assert counts=={96:144,513:192}
 assert not any(x['Kernel_Name'].startswith('Cijk_')and'_SB_'in x['Kernel_Name']for x in rows)
 return dict(passed=True,mode=mode,host=host,new_tiled_calls_by_M=counts,complete_HSA_projection_image_verified=True,trace_sha256=sha(path),performance_assessed=False)

def cost_case(root,index,p):
 spec=p['case_specs'][index];stem=f'{index:02d}-'+spec['name']
 command=read(root/(stem+'-command.json'));assert command['argv']==p['case_argv'][spec['name']]and command['profiled']is False
 status=read(root/(stem+'-exit.json'));assert status['actual_exit_code']==0 and not status['timed_out']and status['error']is None
 events=[json.loads(x)for x in(root/(stem+'.jsonl')).read_text().splitlines()]
 cost=module('unchanged_native_cost_frame',root/'cost-review.py');guard=module('unchanged_event_plan_guard',root/'q8-weight-hint-normal-model-gates.py')
 point=cost.frame(events,p['expected_identity'][spec['mode']],read(root/'tokens.json'),spec['mode']=='mtp',guard)
 image=module('unchanged_HSA_bytes_guard',root/'image-review.py')
 expected=(root/('expected-candidate.hsaco'if spec['arm']=='original-f32'else'expected-control.hsaco')).read_bytes()
 image.loaded_small(root/(stem+'-images'),expected)
 storage=read(root/(stem+'-storage.json'));assert storage['passed']and not storage['persistent_copy_created']
 assert storage['source_stat']==p['model_assets']['qwen']['stat']and storage['cache_inventory']==p['normal_cache']['inventory_before']
 assert storage['source_bytes']==storage['unencoded_coverage_bytes']==102400491520
 return dict(case=spec['rate_case'],name=spec['name'],mode=spec['mode'],arm=spec['arm'],candidate=spec['arm']=='original-f32',performance_assessed=spec['measured'],predeclared_process_warmup=spec['warmup'],points=[point],quality_assessed=False)

def review(root):
 p=read(root/'plan.json');assert p['schema']=='lie.original-f32-final-qualification.v1'
 for name,pin in p['staged_sha256'].items():assert sha(root/name)==pin,name
 pre=read(root/'masked-preflights.json');assert len(pre)==4 and all(x['actual_exit_code']==0 and x['GPU_masked']for x in pre)
 arrays=numerical(root,p);profiles=[profile(root,p,i)for i in range(2)]
 runs=[cost_case(root,i,p)for i in range(12)];rates=module('exact_unchanged_phase_rate_math',root/'model_walk_rates.py');groups={}
 for mode in ('ar','mtp'):
  selected=[x for x in runs if x['mode']==mode];s=rates.summarize(selected,[2048])
  groups[mode]=dict(PP=s['aggregate']['PP'],TG=s['aggregate']['AR'],pair_deltas=dict(PP=s['order_pair_delta_percent']['PP'],TG=s['order_pair_delta_percent']['AR']),raw_samples=selected)
 return dict(passed=True,plan_sha256=sha(root/'plan.json'),numerical=arrays,model_profiles=profiles,groups=groups,source_model_weights_and_activations_F32=True,performance_assessed=True,task_quality_assessed=False,normal_default_changed=False,future_grant=False)
if __name__=='__main__':
 root=Path(sys.argv[1]);r=dict(passed=False,future_grant=False)
 try:r=review(root)
 except BaseException as error:r['error']=repr(error)
 (root/'independent-review.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps({k:v for k,v in r.items()if k not in('numerical','model_profiles','groups')}))
 raise SystemExit(0 if r['passed']else 1)
