# SPDX-License-Identifier: MIT
def storage_images(r,index,p):
 spec=expected_specs()[index];stem=str(index)+'-'+spec['name'];records=[];panels=[]
 for line in(r/(stem+'.log')).open():
  if line.startswith('LIE_QWEN_ROW_STORAGE '):records.append({k:int(v)for k,v in(item.split('=')for item in line.split()[1:])})
  if line.startswith('LIE_Q2_PANEL_MODEL '):panels.append(json.loads(line.removeprefix('LIE_Q2_PANEL_MODEL ')))
  assert not line.startswith(('LIE_ROW_BACKING_CREATE ','LIE_ROW_BACKING_REJECT '))
 assert records==[dict(status=2,selected=0,reused=0,bytes=0,copy_ns=0,verify_ns=0,scratch_bytes=0,reader_status=0,close_status=0)]
 assert len(panels)==1,'Missing/repeated model preparation decision'
 panel=panels[0]
 if spec['candidate']:
  assert panel['state']=='ready'and panel['slots']==panel['pack_calls']==p['slots']==48
  assert panel['mirror_bytes']==p['mirror_bytes']==15854469120
  assert panel['preparation_time_valid']is True and type(panel['preparation_ns'])is int and panel['preparation_ns']>0
  for k in ['future_session_bytes','reserve_bytes','observed_available_bytes']:assert type(panel[k])is int and panel[k]>0,k
  assert type(panel['deferred_scratch_bytes'])is int and panel['deferred_scratch_bytes']>=0
  assert sum(panel[k]for k in ['mirror_bytes','future_session_bytes','reserve_bytes','deferred_scratch_bytes'])<=panel['observed_available_bytes']
 else:assert panel==dict(state='native',reason='disabled')
 inspected=json.loads((r/(stem+'-storage.json')).read_text())
 assert inspected==json.loads((r/'created-storage.json').read_text())==p['expected_source_storage']
 assert inspected['passed']and inspected['source_stat']==p['model_assets']['qwen']['stat']
 assert inspected['path']==p['model_path']and inspected['unencoded_coverage_bytes']==102400491520
 assert inspected['source_offset']==44806635520 and inspected['source_bytes']==102400491520
 image=r/(stem+'-images');loaded=json.loads((image/'loaded-codeobjects.json').read_text())
 assert loaded['passed']is True and type(loaded['memory_objects_observed'])is int and loaded['memory_objects_observed']>0
 assert[t['name']for t in loaded['targets']]==['parent','candidate']
 for role in ['parent','candidate']:
  source=p['loaded_image_sources_by_arm']['ON'if spec['candidate']else'OFF'][role]
  expected=(r/('expected-'+source+'.hsaco')).read_bytes()
  assert sha(r/('expected-'+source+'.hsaco'))==p['expected_image'][source]['sha256']
  assert(image/('expected-'+role+'.hsaco')).read_bytes()==expected
  assert(image/('loaded-'+role+'-storage.hsaco')).read_bytes()==expected
  target=next(t for t in loaded['targets']if t['name']==role)
  assert target['expected_prefix_bytes']==target['loaded_storage_bytes']==len(expected)
 ready=[json.loads(line)for line in(r/(stem+'.jsonl')).read_text().splitlines()if '"event":"core_ready"'in line.replace(' ', '')]
 assert len(ready)==1 and type(ready[0]['load_to_ready_ns'])is int and ready[0]['load_to_ready_ns']>0
 return dict(direct_original=True,zero_payload_copies=True,reader_unchanged=True,storage=inspected,
  panel_preparation=panel,load_to_ready_ns=ready[0]['load_to_ready_ns'],loaded_images=loaded,
  actual_image_roles=['parent','candidate'],complete_loaded_module_inventory_proven=False)
