# SPDX-License-Identifier: MIT
"""Prepare one complete-chunk GPU comparison from exact R729 imported objects."""
import ast,copy,hashlib,importlib.util,json,shutil,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;O=E/'r713-attention-qk-tagged-component';B=E/'r729-attention-chunk2048-qualifier';N=E/'r728-attention-chunk2048-preparation'
LABEL='lie-attention-chunk2048-20261105-r730'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def function(s,name):
 n=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef)and n.name==name)
 return ''.join(s.splitlines(keepends=True)[n.lineno-1:n.end_lineno])
def replace(s,name,new):return s.replace(function(s,name),new.rstrip()+'\n')
assert not(H/'method-draft.json').exists()
bp=read(B/'masked-build-plan.json');bv=read(B/'verification.json');assert bv['passed']and bv['external_passed']
w=B/bp['label']/'workspace';proof=read(w/'build-receipt.json');assert proof['passed']and not proof['numerical_objects_recompiled']
binary=R/'build/attention-chunk2048-qualifier-r729/lie-attention-chunk2048-qualify';binary.parent.mkdir(exist_ok=True,parents=True)
source=w/proof['binaries']['normal']['path'];assert sha(source)==proof['binaries']['normal']['sha256'];shutil.copyfile(source,binary);binary.chmod(0o500)
for name in ['launch-window.py','drive-window.py','core-case.py','replay.py']:(H/name).write_bytes((O/name).read_bytes())
post=read(N/'post-release-static-review.json');images={r:dict(bytes=v['bytes'],sha256=v['image_sha256'])for r,v in post['static_audit']['objects'].items()}
local={'fixture-numerical':str(binary.relative_to(R)),'core-case.py':str((H/'core-case.py').relative_to(R)),
 'review.py':str((H/'review.py').relative_to(R)),'review-attention-query-group.py':'tools/qualification/review-attention-query-group.py',
 'attention_chunk2048_cases.py':'tools/qualification/attention_chunk2048_cases.py'}
for role,v in images.items():
 path=N/'postreview-images'/role/'co00.hsaco';assert sha(path)==v['sha256'];local['expected-'+role+'.hsaco']=str(path.relative_to(R))
old=read(O/'window-plan.json')
for name,path in old['local_inputs'].items():
 if name.startswith('mask-'):assert sha(R/path)==old['staged_sha256'][name];local[name]=path
sys.path.insert(0,str(R/'tools/qualification'));from attention_chunk2048_cases import extended_specs
spec=importlib.util.spec_from_file_location('attention_reader',R/'tools/qualification/review-attention-query-group.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def size(cases):
 return 20+sum(64+8*s['n']*(m.PITCH+m.WIDTH)+8*(s['n']-(s['n']-1)//4*4)*m.WIDTH+4*len(m.oracle_rows(s))+8*len(m.oracle_rows(s))*m.WIDTH+4*m.GUARD for s in cases)
assert size(m.specs())==1086929404
cases=extended_specs(m.specs());archive_bytes=size(cases);assert len(cases)==29 and sum(s['n']*m.WIDTH for s in cases)==176615424 and archive_bytes<2**31
child=dict(schema='synapse-lie.attention-chunk2048-component.v1',performance_assessed=False,mask_sha256={n:sha(R/p)for n,p in local.items()if n.startswith('mask-')},loaded_images=images)
p=copy.deepcopy(old)
for k in ['analysis_source_sha256','previous_registry_event','previous_registry_sha256','predecessor','method_checks_sha256','live_state_verified_for_new_scope','reader_verification_sha256','predecessor_artifact_hashes']:p.pop(k,None)
p.update(schema='synapse-lie.attention-chunk2048-window.v1',label=LABEL,method_only_draft=True,predecessor_pending=bp['label'],
 predecessor_pending_plan_sha256=sha(B/'masked-build-plan.json'),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
 local_inputs=local,staged_sha256={n:sha(R/path)for n,path in local.items()},staged_sizes={n:(R/path).stat().st_size for n,path in local.items()},
 preflight_identities={'fixture-numerical':proof['build_info']},child_plans={'numerical':child},
 child_plan_sha256={'numerical':hashlib.sha256((json.dumps(child,sort_keys=True,indent=2)+'\n').encode()).hexdigest()},loaded_images={'numerical':images},
 case_image_files={r:'expected-'+r+'.hsaco'for r in images},expected_image_sha256={'expected-'+r+'.hsaco':v['sha256']for r,v in images.items()},
 installed_files=bp['installed_files'],boot_id=bp['boot_id'],model_assets=bp['model_assets'],registry_path=bp['registry_path'],
 array_archive_uncompressed_bytes=archive_bytes,
 operation_contract=dict(old['operation_contract'],variant_axis='Compile-time-full2048-query-chunk',records=29,changed_input_graph_replays=9,arithmetic_changed=False,precision_changed=False),
 numerical_contract=dict(old['numerical_contract'],FP64_all_nontimed_rows='All original small rows; explicit new full2048 graph first-middle-last rows',FP64_full_chunk_graph_rows='first-middle-last'),
 image_role_purpose={'numerical':'Actual selected R718 parent versus frozen R728 complete-chunk candidate; imported exact objects, no numerical rebuild.'},
 graph_symbols={phase:{'native':post['static_audit']['objects']['parent']['functions'][phase]['symbol'],'candidate':post['static_audit']['objects']['candidate']['functions'][phase]['symbol']}for phase in ['early','late']},
 source_sha256={str((R/f).relative_to(R)):sha(R/f)for f in local.values()if(R/f).suffix=='.py'},
 build_proof_sha256=sha(w/'build-receipt.json'),prior_CPU_static_preparation_sha256=sha(N/'post-release-static-review.json'),
 raw_array_collection='Full arrays retained/hash-verified on .157; independent complete CPU replay after release. Metadata/images locally; raw arrays outside Git.',
 hypothesis='Fix only2048/0 query geometry already enforced by ordinary-prefill C17 caller. Same masks, arithmetic, precision, seven barriers and exact selected parent; small/tail/last-only fallback unchanged. Fewer generic instructions do not establish operator or model benefit.',
 authorization='Standing user .157 authorization, CPU100C, owner-waived five FDs and ports; one bounded synthetic comparison, no model inference/build/install/tuning/cleanup/future grant.')
s=(O/'window-runner.py').read_text();f=function(s,'stage_bundle');i=f.index('    if set(expected) != ');z=f.index(':\n',i);s=replace(s,'stage_bundle',f[:i]+'    if set(expected) != '+repr(set(local))+f[z:])
f=function(s,'validate_scope');node=next(n for n in ast.parse(f).body[0].body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='expected'for t in n.targets));expected={k:p[k]for k in ast.literal_eval(node.value)};i=f.index('    expected=');z=f.index('\n',i);s=replace(s,'validate_scope',f[:i]+'    expected='+repr(expected)+f[z:])
s=replace(s,'validate_preflight','def validate_preflight(info,name):\n    expected='+repr(p['preflight_identities'])+'\n    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")')
(H/'window-runner.py').write_text(s);(H/'external-check.py').write_text((O/'external-check.py').read_text().replace(old['label'],LABEL))
test=(O/'test-method.py').read_text();before="child=subprocess.run([str(stage/name),'--build-info'],capture_output=True,timeout=20);assert child.returncode==0\n        info=json.loads(child.stdout);keeper.validate_preflight(info,name)";after="info=copy.deepcopy(plan['preflight_identities'][name]);keeper.validate_preflight(info,name)";assert test.count(before)==1;test=test.replace(before,after)
test=test.replace('actual_nonzero_child_exit_preserved=True,','actual_nonzero_child_exit_preserved=True,local_HIP_preflight_executed=False,remote_masked_preflight_required=True,')
(H/'test-method.py').write_text(test)
for field,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[field]=sha(H/name)
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(prepared=True,GPU_used=False,staged_files=len(local),full_output_elements=176615424,raw_archive_bytes=archive_bytes)))
