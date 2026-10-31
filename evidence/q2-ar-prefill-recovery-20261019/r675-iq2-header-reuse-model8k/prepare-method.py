# SPDX-License-Identifier: MIT
"""Freeze the current matched IQ2 model method, not an operator-to-model estimate."""
import ast,copy,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
O=E/'r662-q2-reuse4-model8k';PREP=E/'r674-iq2-header-reuse-model-preparation';P=E/'r673-iq2-header-reuse-component'
LABEL='lie-iq2-header-reuse-model8k-20261031-r675';SCHEMA='synapse-lie.iq2-header-reuse-model8k.v1'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def function(text,name):
    n=next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)and n.name==name)
    return ''.join(text.splitlines(True)[n.lineno-1:n.end_lineno])
def replace(text,name,new):
    old=function(text,name);assert text.count(old)==1
    return text.replace(old,new.rstrip()+'\n',1)
assert not(H/'method-draft.json').exists()
prep=read(PREP/'result.json');build=read(PREP/'build-receipt.json')
assert prep['passed']and read(PREP/'verification.json')['passed']and not prep['GPU_used']
assert read(P/'publication-verification.json')['passed']and read(P/'analysis.json')['decision']=='RETAIN_FOR_MATCHED_MODEL_QUALIFICATION'
for name,want in prep['source_sha256'].items():assert sha(R/name)==want,name
for pin in [*build['binaries'].values(),*build['archives'].values(),build['qualified_object']]:assert sha(R/pin['path'])==pin['sha256']
(H/'build-receipt.json').write_bytes((PREP/'build-receipt.json').read_bytes())
old=read(O/'window-plan.json');p=copy.deepcopy(old)
for name in ['walk-review.py','storage-inspect.py','window_progress.py','created-storage.json','reference-frontiers.json']:
    (H/name).write_bytes((O/name).read_bytes())
for name in ['launch-window.py','drive-window.py','collect.py','replay.py','external-check.py','core-case.py','review.py','test-method.py','test-freeze.py']:
    text=(O/name).read_text().replace(old['label'],LABEL).replace(old['schema'],SCHEMA)
    text=text.replace('LIE_DIAG_Q2_REUSE4','LIE_DIAG_IQ2_HEADER_REUSE')
    text=text.replace('native_q2_kernel','native_iq2_kernel').replace('candidate_q2_kernel','candidate_iq2_kernel')
    text=text.replace('actual_reuse4_Q2','actual_header_reuse_IQ2')
    (H/name).write_text(text)
q=read(E/'r671-iq2-feature-header-reuse/build-result.json')
names={role:subprocess.check_output(['c++filt',q[key]['symbol']],text=True).strip()
    for role,key in [('parent','selected_current'),('candidate','candidate')]}
tail=read(E/'r589-iq2-global32-model8k/window-plan.json')['native_tail_kernel']
images={}
matched=[x for x in (PREP/'parent-complete-images').glob('*.hsaco')if sha(x)==q['selected_current']['image']['sha256']]
assert len(matched)==1
images['parent']=dict(path=str(matched[0].relative_to(R)),sha256=sha(matched[0]))
images['candidate']=build['candidate_image']
counts=copy.deepcopy(old['expected_control_2k_counts']);assert counts[names['parent']]==counts[tail]==48
prior=read(P/'window-plan.json')
for key in ['predecessor','previous_registry_event','previous_registry_sha256','analysis_source_sha256','method_checks_sha256',
    'native_q2_kernel','candidate_q2_kernel','expected_q2_dispatch_counts']:
    p.pop(key,None)
source=dict(prep['source_sha256'])
for name in ['kernels/hip/qwen_flash/iq2_paired_owner.inc','kernels/hip/qwen_flash/iq2_feature_wide.hip','tools/qualification/iq2-feature-header-reuse-probe.hip','tools/qualification/iq2-feature-header-reuse-probe.h']:
    assert sha(R/name)==q['source_sha256'][name];source[name]=sha(R/name)
p.update(label=LABEL,schema=SCHEMA,method_only_draft=True,
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
    hypothesis='Reuse the original raw F16 IQ2 header across four BK2 stages of the current BN128 wide128 producer; exact R671/R673 object through shared C17 owner.',
    isolation='Same executable/path/fatbin;sole LIE_DIAG_IQ2_HEADER_REUSE OFF/ON. Existing ordinary2K..8K eligibility and native64 tails remain. Two8K diagnostic traces,two warmups,four C1AR PP2048/TG128 ABBA walks.',
    base_acceptance_receipt='docs/development/validation/qwen-iq2-header-reuse-component-2026-10-31.json',
    base_preparation_receipt=str((H/'build-receipt.json').relative_to(R)),build_receipt_sha256=sha(H/'build-receipt.json'),
    base_preparation_validation_sha256=sha(PREP/'result.json'),component_verification_sha256=sha(P/'publication-verification.json'),
    binary_source_sha256_at_build=build['source_sha256'],current_source_sha256=source,source_sha256=source,
    control_binary_sha256=build['binaries']['captured']['sha256'],candidate_binary_sha256=build['binaries']['captured']['sha256'],
    control_hip_fatbin_sha256=build['hip_fatbin_sha256'],hip_fatbin_sha256=build['hip_fatbin_sha256'],
    expected_image={role:dict(bytes=(R/pin['path']).stat().st_size,sha256=pin['sha256'])for role,pin in images.items()},
    loaded_module_audit_scope='Actual complete current native wide128 and exact R671/R673 private images in both arms;other36 normal images statically exact,not a full runtime census.',
    loaded_module_audit_sha256=images['candidate']['sha256'],
    native_iq2_kernel=names['parent'],candidate_iq2_kernel=names['candidate'],native_tail_kernel=tail,
    expected_control_2k_counts=counts,expected_iq2_dispatch_counts={'wide_per_chunk':48,'native_tail_per_chunk':48,'chunks_per_profile':4,'complete_IQ2_calls_per_profile':384},
    iq2_max_compact_rows=28160,
    selector='Private shared C17 existing gfx1151 BN128 ordinary2048-token/realIQ2_XXS/M640/K2560 gate,normalphysical2K..8K only;equal module residency,no retry.',
    qualification='R673870full pairs/3264FP64/current48maps/actual images and mixed-route timing;R6743C17/ASan/UBSan/LSan/recipe tests,actual runtime binding and three client links. Model launch/rates pending.',
    predecessor_pending=prior['label'],predecessor_pending_plan_sha256=sha(P/'window-plan.json'),
    predecessor_artifact_hashes=read(P/prior['label']/'strong-closure.json')['artifact_hashes'],
    private_OFF_module_residency_proven=False,performance_assessed=False)
binding=dict(passed=True,shared_frontends=True,C17_phase_owner=True,all37_selected_GPU_images_exact=True,
    accepted_full_function_metadata_exact=True,actual_host_call_chain_verified=True,complete_model_overhead_included=True,
    build_receipt_sha256=p['build_receipt_sha256'],binary_sha256=p['control_binary_sha256'],
    new_precision_narrowing=False,new_quantization=False,
    **{k:p[k]for k in ['native_iq2_kernel','candidate_iq2_kernel','expected_image']})
(H/'binding.json').write_text(json.dumps(binding,indent=2)+'\n')
inputs={name:str((H/name).relative_to(R))for name in ['core-case.py','walk-review.py','profile-review.py','review.py','storage-inspect.py','window_progress.py','created-storage.json','reference-frontiers.json','binding.json']}
inputs['tokens.json']=old['local_inputs']['tokens.json'];inputs['qwen-bench']=build['binaries']['captured']['path']
for role,pin in images.items():inputs['expected-'+role+'.hsaco']=pin['path']
info=read(PREP/'masked-captured.log')
# profile-review.py is prepared before this method composer is invoked.
p.update(local_inputs=inputs,staged_sha256={n:sha(R/path)for n,path in inputs.items()},
    staged_sizes={n:(R/path).stat().st_size for n,path in inputs.items()},expected_build_info={'qwen-control':info,'qwen-candidate':info})
runner=(O/'window-runner.py').read_text()
scope=function(runner,'validate_scope');nodes=ast.parse(scope).body[0].body
fixed=next(n for n in nodes if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='fixed'for t in n.targets))
legacy=ast.literal_eval(fixed.value);values={k:p[k]for k in legacy if k in p}
for k in ['native_iq2_kernel','candidate_iq2_kernel','native_tail_kernel','expected_iq2_dispatch_counts','iq2_max_compact_rows']:values[k]=p[k]
lines=scope.splitlines(True);lines[fixed.lineno-1:fixed.end_lineno]=['    fixed = '+repr(values)+'\n']
runner=replace(runner,'validate_scope',''.join(lines));(H/'window-runner.py').write_text(runner)
for field,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[field]=sha(H/name)
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
test=(H/'test-method.py').read_text().replace("OLD=E/'r635-q2-code-global32-model8k'","OLD=E/'r662-q2-reuse4-model8k'")
test=test.replace("[256,1,1,5120,657,1]","[256,1,1,1280,657,1]")
anchor="   for _ in range(count):add(name,shape)";assert test.count(anchor)==1
test=test.replace(anchor,"   if name==p['native_tail_kernel']:shape=[256,1,1,2560,657,1]\n"+anchor,1)
(H/'test-method.py').write_text(test)
(H/'method-adaptation.json').write_text(json.dumps(dict(CPU_only=True,GPU_used=False,keeper_donor=str(O),
    keeper_changes=['validate_scope only'],numerical_build=False,current_parent='R654 qualified by R655',
    normal_HC_and_SSM_and_native64_tails_preserved=True,future_grant=False),indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,staged_files=len(inputs),cases=p['cases'],same_binary=True)))
