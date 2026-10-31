# SPDX-License-Identifier: MIT
"""Bind the existing complete model-walk protocol to the shared R645 HC owner."""
import ast,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
O=E/'r635-q2-code-global32-model8k';B=E/'r645-hc-up-panel-model-integration';C=E/'r644-hc-up-panel-component'
read=lambda p:json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def replace_function(s,name,body):
 n=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)and n.name==name)
 lines=s.splitlines(True);return ''.join(lines[:n.lineno-1])+body.rstrip()+'\n'+''.join(lines[n.end_lineno:])
assert not (H/'method-draft.json').exists()
build=read(B/'linked-model-receipt.json');verified=read(B/'integration-verification.json');cap=read(H/'capture-build-receipt.json')
assert build['passed'] and verified['passed'] and verified['CPU_CTests']==13 and cap['passed']
for source,digest in verified['source_sha256'].items():assert sha(R/source)==digest,source
for pin in [*build['archives'].values(),*build['binaries'].values(),cap['binary']]:assert sha(R/pin['path'])==pin['sha256']
assert read(C/'result.json')['passed'] and read(C/'independent-exact-CPU-replay.json')['passed']
old=read(O/'window-plan.json');p=json.loads(json.dumps(old));label='lie-hc-up-panel-model8k-20261031-r646';schema='synapse-lie.hc-up-panel-model8k.v1'
for name in ['core-case.py','walk-review.py','storage-inspect.py','window_progress.py','created-storage.json','reference-frontiers.json','window-runner.py','review.py','launch-window.py','drive-window.py','collect.py','replay.py','external-check.py']:
 s=(O/name).read_text().replace(old['label'],label).replace(old['schema'],schema)
 if name in ('core-case.py','review.py'):
  s=s.replace('LIE_DIAG_Q2_CODE_GLOBAL32','LIE_DIAG_HC_UP_PANEL')
  s=s.replace("'1'if spec['candidate']else'0'","'1'if spec['candidate']else'prepared-native'")
  s=s.replace("'1'if s['candidate']else'0'","'1'if s['candidate']else'prepared-native'")
 if name=='core-case.py':
  a="(r/(stem+'-exit.json')).write_text(json.dumps(dict(actual_exit_code=0,model_exit_code=0,model_timed_out=False,error=None))+'\\n')"
  assert s.count(a)==1
  s=s.replace(a,"subprocess.run([sys.executable,'-B',str(r/'hc-inventory.py'),str(r),stem],env=masked,check=True,timeout=30)\n   "+a)
 if name=='review.py':
  s=s.replace("roles=['parent','candidate']","roles=['parent','candidate','carry']")
  s=s.replace("{'OFF':['parent','candidate'],'ON':['parent','candidate']}","{'OFF':['parent','candidate','carry'],'ON':['parent','candidate','carry']}")
  s=s.replace("for role in ['parent','candidate']:","for role in ['parent','candidate','carry']:")
  a=' return dict(direct_original=True,';assert s.count(a)==1
  s=s.replace(a," hc=hc_preparation(r,stem,spec,p)\n"+a.replace('direct_original=True,','direct_original=True,hc_preparation=hc,'))
  start=s.index(" assert b['passed']",s.index('def check(r,want):'));end=s.index(' profiles=[',start)
  s=s[:start]+''' assert b['passed'] and b['shared_frontends'] and b['C17_phase_owner']
 assert b['accepted_full_GPU_images_exact'] and b['actual_host_call_chain_built']
 assert b['build_receipt_sha256']==p['build_receipt_sha256']
 assert b['binary_sha256']==p['control_binary_sha256']==p['candidate_binary_sha256']==p['staged_sha256']['qwen-bench']
 assert not b['new_precision_narrowing'] and not b['new_quantization']
 assert p['same_binary']is True and p['same_executable_path']is True and p['normal_default_changed']is False
 assert p['variant_environment_by_arm']=={'OFF':'prepared-native','ON':'1'}
 assert p['profile_depths']==[8192]
 for k in ['native_hc_kernels','candidate_hc_kernels','pack_kernel','expected_image']:assert p[k]==b[k]
'''+s[end:]
  s=s.replace('actual_global32_Q2_launches_verified=True','actual_HC_panel_launches_verified=True')
  insertion=s.index('def check_case(')
  s=s[:insertion]+'''def hc_preparation(r,stem,spec,p):
 rows=[json.loads(line.removeprefix('LIE_HC_UP_PANEL_MODEL '))for line in(r/(stem+'.log')).read_text().splitlines()if line.startswith('LIE_HC_UP_PANEL_MODEL ')]
 assert len(rows)==1 and rows[0]['state']=='ready','HC mirrors not prepared'
 q=rows[0];assert q['consumer']==('panel'if spec['candidate']else'native')
 assert q['slots']==q['pack_calls']==96 and q['mirror_bytes']==629145600
 assert q['preparation_time_valid']is True and type(q['preparation_ns'])is int and q['preparation_ns']>0
 for k in ['future_session_bytes','reserve_bytes','observed_available_bytes']:
  assert type(q[k])is int and q[k]>0
 assert type(q['deferred_scratch_bytes'])is int and q['deferred_scratch_bytes']>=0
 inventory=json.loads((r/(stem+'-hc-inventory.json')).read_text())
 assert inventory==json.loads((r/'expected-hc-inventory.json').read_text())==p['expected_hc_inventory']
 assert inventory['actual_source_slots']==96 and inventory['mirror_bytes']==q['mirror_bytes']
 return dict(actual_source_inventory=inventory,model_preparation=q)

'''+s[insertion:]
  # Memory geometry is deterministic across all matched arms; observations
  # and one-time preparation latency are preserved, not fitted or equalized.
  a=' for v in profiles:assert v[\'output_ids\']';assert s.count(a)==1
  s=s.replace(a," preparations=[x['policy']['hc_preparation']['model_preparation']for x in profiles+runs]\n for k in ['slots','pack_calls','mirror_bytes','future_session_bytes','deferred_scratch_bytes','reserve_bytes']:\n  assert len({x[k]for x in preparations})==1,k\n"+a)
 (H/name).write_text(s)
isa=read(E/'r643-hc-up-panel-implementation/isa-receipt.json')
native={};private={}
for x in isa['private_variants']:
 native[x['role']]=subprocess.check_output(['c++filt',x['parent_symbol']],text=True).strip()
 private[x['role']]=subprocess.check_output(['c++filt',x['private_symbol']],text=True).strip()
pack=subprocess.check_output(['c++filt',isa['pack']['symbol']],text=True).strip()
image={};images={}
for role,src in [('parent','deferred'),('candidate','view'),('carry','pack')]:
 digest=build['image_inputs'][src]
 matches=[p for p in (B/(src+'-complete-images')).glob('*.hsaco')if sha(p)==digest];assert len(matches)==1
 images[role]=matches[0];image[role]=dict(bytes=matches[0].stat().st_size,sha256=digest)
for key in ['native_q2_kernel','candidate_q2_kernel','expected_q2_dispatch_counts','prior_short_model_qualification','predecessor','previous_registry_event','previous_registry_sha256','method_checks_sha256','analysis_source_sha256']:
 p.pop(key,None)
p.update(label=label,schema=schema,method_only_draft=True,
 hypothesis='Lossless original-F16 HC-up panel delivery through the shared C17 model owner, one preparation/model, comparing both exact R644 consumers against resident native controls.',
 isolation='One identical executable/path. Only HC panel prepared-native versus panel. Original physical8K corpus,C1AR/noMTP,PP2048/chunk2048/TG128,capacity262273/Yarn2,RAM0/liveOFF/SSD0,restoreauto. Two8K/TG1profiles,two full8Kprocess warmups,four2K-8KABBA walks. All3complete GPUimages resident in both arms. No model timing reused.',
 native_hc_kernels=native,candidate_hc_kernels=private,pack_kernel=pack,
 expected_hc_dispatch_counts=dict(deferred_per_chunk=46,view_per_chunk=48,chunks_per_profile=4,packs_per_model=96),
 image_role_meanings=dict(parent='complete deferred native+panel image',candidate='complete normalized-view native+panel image',carry='raw integer packer image'),
 expected_image=image,control_binary_sha256=cap['binary']['sha256'],candidate_binary_sha256=cap['binary']['sha256'],
 control_hip_fatbin_sha256=cap['hip_fatbin_sha256'],hip_fatbin_sha256=cap['hip_fatbin_sha256'],
 build_receipt_sha256=sha(B/'linked-model-receipt.json'),
 base_preparation_receipt=str((B/'linked-model-receipt.json').relative_to(R)),base_preparation_receipt_sha256=sha(B/'linked-model-receipt.json'),
 base_acceptance_receipt='docs/development/validation/qwen-hc-up-panel-component-r644-2026-10-31.json',
 component_verification_sha256=sha(C/'result.json'),loaded_module_audit_sha256=sha(H/'capture-build-receipt.json'),
 binary_source_sha256_at_build=verified['source_sha256'],source_sha256=dict(verified['source_sha256'],**cap['source_sha256']),current_source_sha256=verified['source_sha256'],
 same_binary=True,same_executable_path=True,candidate_is_normal_default=False,normal_default_changed=False,
 variant_environment_by_arm={'OFF':'prepared-native','ON':'1'},
 selector='Private shared C17 original-F16 HC mirror owner; only ordinary2048-row deferred/normalized-view consumers, no allocation/pack/query in forward, native decode/tails/other routes retained.',
 qualification=dict(preparation='R64513CPU contracts/sanitizers and16current compiles; actualsharedbench/server/capturedlinks; exact3R644images; only post-measurement3imagecapturewrapper rebuilt.',
  numerics='R644121fullbit-exactarraypairs/560FP64/38graphs. New originalmodel full128IDstreams at all4prefixes and profile outputs equal retained native witnesses; no task-quality gate.',
  launch='Exactly96GPU packs before firstembed/model in BOTH arms.46deferred+48view per2048chunk; candidate substitutes all376targetcalls/profile and nothing in decode. Complete3loadedimages exact in both.'),
 predecessor_pending=read(C/'window-plan.json')['label'],predecessor_pending_plan_sha256=sha(C/'window-plan.json'),
 source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),source_has_frozen_uncommitted_qualification_updates=True,
 private_OFF_module_residency_proven=False,complete_loaded_module_inventory_proven=False,
 loaded_module_audit_scope='All37static model images exact; three complete HC native/private/packer images required actually loaded in both arms, not entire runtime module inventory.',
 loaded_image_sources_by_arm={a:{r:r for r in images}for a in ('OFF','ON')},loaded_image_scope_by_arm={a:list(images)for a in ('OFF','ON')},
 whole_seconds=2400,review_seconds=300,normal_selected='R627',normal_selected_runtime_unchanged=True)
p['expected_build_info']={k:read(H/'masked-captured.log')for k in ('qwen-control','qwen-candidate')}
assert p['expected_build_info']==old['expected_build_info']
inventory=read(H/'readonly-live.json')['inventory'];assert inventory['passed']and inventory['actual_source_slots']==96
(H/'expected-hc-inventory.json').write_text(json.dumps(inventory,indent=2)+'\n');p['expected_hc_inventory']=inventory
binding=dict(passed=True,shared_frontends=True,C17_phase_owner=True,accepted_full_GPU_images_exact=True,
 actual_host_call_chain_built=True,build_receipt_sha256=p['build_receipt_sha256'],binary_sha256=p['control_binary_sha256'],
 new_precision_narrowing=False,new_quantization=False,**{k:p[k]for k in ['native_hc_kernels','candidate_hc_kernels','pack_kernel','expected_image']})
(H/'binding.json').write_text(json.dumps(binding,indent=2)+'\n')
inputs={n:str((H/n).relative_to(R))for n in ['core-case.py','walk-review.py','review.py','profile-review.py','storage-inspect.py','window_progress.py','created-storage.json','reference-frontiers.json','binding.json','hc-inventory.py','expected-hc-inventory.json']}
inputs['qwen-bench']=cap['binary']['path'];inputs['tokens.json']=old['local_inputs']['tokens.json']
for role,path in images.items():inputs['expected-'+role+'.hsaco']=str(path.relative_to(R))
p.update(local_inputs=inputs,staged_sha256={n:sha(R/f)for n,f in inputs.items()},staged_sizes={n:(R/f).stat().st_size for n,f in inputs.items()})
# Preserve all owned admission/execution/retirement helpers and main. Only the
# exact new scope constants, image inventory and stage literal change.
s=(H/'window-runner.py').read_text();tree=ast.parse(s)
node=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='validate_scope')
assign=next(n for n in node.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='fixed'for t in n.targets))
keys=set(ast.literal_eval(assign.value));keys-={'native_q2_kernel','candidate_q2_kernel','expected_q2_dispatch_counts','prior_short_model_qualification'}
keys|={'native_hc_kernels','candidate_hc_kernels','pack_kernel','expected_hc_dispatch_counts','image_role_meanings','expected_hc_inventory'}
lines=s.splitlines(True);lines[assign.lineno-1:assign.end_lineno]=['    fixed = '+repr({k:p[k]for k in sorted(keys)if k in p})+'\n'];s=''.join(lines)
s=s.replace("for role in ['parent','candidate']:","for role in ['parent','candidate','carry']:")
for func,variable in [('validate_scope','names'),('stage_bundle',None)]:
 tree=ast.parse(s);node=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name==func)
 if variable:
  n=next(n for n in node.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id==variable for t in n.targets))
  lines=s.splitlines(True);lines[n.lineno-1:n.end_lineno]=['    names = '+repr(set(inputs))+'\n'];s=''.join(lines)
 else:
  condition=next(n for n in node.body if isinstance(n,ast.If));n=condition.test.comparators[0];assert n.lineno==n.end_lineno
  lines=s.splitlines(True);line=lines[n.lineno-1];lines[n.lineno-1]=line[:n.col_offset]+repr(set(inputs))+line[n.end_col_offset:];s=''.join(lines)
(H/'window-runner.py').write_text(s)
for key,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[key]=sha(H/name)
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(prepared=True,GPU_used=False,cases=p['cases'],same_binary=True,images=3)))
