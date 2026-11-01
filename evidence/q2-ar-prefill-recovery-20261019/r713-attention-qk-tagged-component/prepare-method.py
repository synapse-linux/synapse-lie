# SPDX-License-Identifier: MIT
"""Bind exact attention artifacts to the retained owned-window lifecycle."""
import ast,copy,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;O=E/'r711-attention-qk-prune-component'
LABEL='lie-attention-qk-tagged-20261101-r713'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def function(s,name):
    n=next(x for x in ast.parse(s).body if isinstance(x,ast.FunctionDef)and x.name==name)
    return ''.join(s.splitlines(keepends=True)[n.lineno-1:n.end_lineno])
def replace(s,name,new):return s.replace(function(s,name),new.rstrip()+'\n')
def put(n,s):
    with(H/n).open('x')as f:f.write(s)
assert not(H/'method-draft.json').exists()
b=read(H/'build-result.json');assert b['passed']and not b['GPU_used']and not b['numerical_objects_recompiled']
assert read(H/'reader-tests-thermal/result.json')['exit_code']==0
assert read(H/'loaded-reader-controls.json')['passed']
for n,w in b['source_sha256'].items():assert sha(R/n)==w,n
for pin in [b['binary'],*b['objects'].values(),*b['expected_images'].values()]:assert sha(R/pin['path'])==pin['sha256']
for name in ['launch-window.py','drive-window.py','replay.py']:put(name,(O/name).read_text())
local={'fixture-numerical':b['binary']['path'],'core-case.py':str((H/'core-case.py').relative_to(R)),
 'review.py':str((H/'review.py').relative_to(R)),'review-attention-query-group.py':'tools/qualification/review-attention-query-group.py'}
images={role:{k:v[k]for k in ('bytes','sha256')}for role,v in b['expected_images'].items()}
image_files={role:'expected-'+role+'.hsaco'for role in images}
for role,v in b['expected_images'].items():local[image_files[role]]=v['path']
old_masks=read(E/'r639-attention-wave-staging-component/window-plan.json')
for name,path in old_masks['local_inputs'].items():
    if name.startswith('mask-'):
        assert sha(R/path)==old_masks['staged_sha256'][name];local[name]=path
mask_sha={n:sha(R/f)for n,f in local.items()if n.startswith('mask-')}
child=dict(schema='synapse-lie.attention-qk-tagged-component.v1',performance_assessed=False,
 mask_sha256=mask_sha,loaded_images=images)
old=read(O/'window-plan.json');p=copy.deepcopy(old)
for k in ['analysis_source_sha256','previous_registry_event','previous_registry_sha256','predecessor','method_checks_sha256','live_state_verified_for_new_scope','reader_verification_sha256']:p.pop(k,None)
p.update(schema='synapse-lie.attention-qk-tagged-window.v1',label=LABEL,
 source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),method_only_draft=True,
 predecessor_pending=old['label'],predecessor_pending_plan_sha256=sha(O/'window-plan.json'),
 predecessor_artifact_hashes=read(O/old['label']/'strong-closure.json')['artifact_hashes'],
 local_inputs=local,staged_sha256={n:sha(R/f)for n,f in local.items()},staged_sizes={n:(R/f).stat().st_size for n,f in local.items()},
 preflight_identities={'fixture-numerical':b['binary']['build_info']},child_plans={'numerical':child},
 child_plan_sha256={'numerical':hashlib.sha256((json.dumps(child,sort_keys=True,indent=2)+'\n').encode()).hexdigest()},
 loaded_images={'numerical':images},graph_symbols=b['graph_symbols'],
 expected_image_sha256={image_files[k]:v['sha256']for k,v in images.items()},case_image_files=image_files,
 fixture_argv={'numerical':['../fixture-numerical','--qualify','.']},fixed_environment={'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'},
 array_archive_uncompressed_bytes=1086929404,
 operation_contract=dict(old_masks['operation_contract'],variant_axis='Compact-list-query-tags-for-wholly-masked-QK-only',
  all_native_block_barriers_retained=True,extra_LDS_bytes=0,query_group_choices=[4,4],arithmetic_changed=False,precision_changed=False),
 numerical_contract=old_masks['numerical_contract'],
 comparison_contract=dict(all_samples_retained=True,minimum_gain_threshold=None,context_cutoff_fitted=False,
  source_mask_run='R428/R639 retained actual ordinal0;historical fixed-operand replay,not current model routing',
  scope='Complete attention operator,8K/32K/128K/256K x saved-actual/identical masks. Four warmups plus two ABBA blocks per cell,device-event and completed wall times. No modelPP/TG.'),
 source_sha256=b['source_sha256']|{str((R/f).relative_to(R)):sha(R/f)for f in local.values()if (R/f).suffix=='.py'},
 build_proof_sha256=sha(H/'build-result.json'),prior_CPU_static_preparation_sha256=sha(H/'build-result.json'),
 image_role_purpose={'numerical':'Selected R6547function native module and exact R7122function compact-tag QK module;no numerical recompilation.'},
 raw_array_collection='Full uncompressed arrays retained/hash-verified on .157,independent GPU-masked saved CPU replay after release. Only metadata/images locally;raw arrays outside Git.',
 hypothesis='Retain four-query K/V reuse and every original barrier,softmax/PV and precision boundary. Four query bits are encoded once during existing compact-list emission. Gathered tags bypass only8QKWMMA sites with explicit zero score publication;wide bitmap fallback always runs native QK. No extra LDS or per-key-tile global mask probe. Tag/branch overhead may outweigh saved QK;no expected speedup or admission.')
s=(O/'window-runner.py').read_text();f=function(s,'stage_bundle');i=f.index('    if set(expected) != ');z=f.index(':\n',i)
s=replace(s,'stage_bundle',f[:i]+'    if set(expected) != '+repr(set(local))+f[z:])
f=function(s,'validate_scope');node=next(n for n in ast.parse(f).body[0].body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='expected'for t in n.targets))
expected={k:p[k]for k in ast.literal_eval(node.value)};i=f.index('    expected=');z=f.index('\n',i)
s=replace(s,'validate_scope',f[:i]+'    expected='+repr(expected)+f[z:])
s=replace(s,'validate_preflight','def validate_preflight(info,name):\n    expected='+repr(p['preflight_identities'])+'\n    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")')
put('window-runner.py',s)
put('external-check.py',(O/'external-check.py').read_text().replace(old['label'],LABEL))
test=(O/'test-method.py').read_text()
put('test-method.py',test);put('test-freeze.py',(O/'test-freeze.py').read_text())
freeze=(O/'freeze-plan.py').read_text().replace("P = H.parent / 'r707-hc-down-rowpair-component'","P = H.parent / 'r709-q8-weight-tile-component'")
freeze=freeze.replace("reader['negative_controls']>=100","reader['negative_controls']==49").replace('reader-tests-r2-thermal/result.json','reader-tests-thermal/result.json')
freeze=freeze.replace("==verified['artifact_hashes_verified']==29","==verified['artifact_hashes_verified']==27")
freeze=freeze.replace("P = H.parent / 'r709-q8-weight-tile-component'","P = H.parent / 'r711-attention-qk-prune-component'")
freeze=freeze.replace("==verified['artifact_hashes_verified']==27","==verified['artifact_hashes_verified']==36").replace("Path(name).name!='arrays.bin.gz'","Path(name).name!='arrays.bin'")
put('freeze-plan.py',freeze)
for field,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[field]=sha(H/name)
put('method-draft.json',json.dumps(p,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(prepared=True,GPU_used=False,staged_files=len(local),raw_archive_bytes=p['array_archive_uncompressed_bytes'])))
