# SPDX-License-Identifier: MIT
"""Prepare the qualified HC producer's canonical shared-core model comparison."""
import ast
import hashlib
import json
from pathlib import Path
import struct
import subprocess

H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
OLD=E/'r508-hc-moe-matched-model256k';PRIOR=E/'r569-hc-moe-balanced-model8k'
BUILD=E/'r568-hc-moe-balanced-model-preparation'
read=lambda p:json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(n,d):(H/n).write_text(json.dumps(d,indent=2)+'\n')
assert not(H/'method-draft.json').exists()
receipt=R/'docs/development/validation/qwen-hc-moe-balanced-model-preparation-2026-10-29.json'
b=read(receipt);build=read(BUILD/'build-receipt.json')
assert b['passed']and b['actual_CTests']==51 and read(BUILD/'final-checks.json')['passed']
assert build['old24_GPU_functions_and_full_metadata_exact']and build['other35_complete_GPU_images_exact']
assert build['balanced_GPU_function_and_metadata_exact_to_R567']and build['shared_bench_server_captured']
assert not b['normal_default_changed']and not b['original_model_GPU_launch_verified']
for n,d in b['source_sha256'].items():assert sha(R/n)==d,n
for pin in b['binaries'].values():assert sha(R/pin['path'])==pin['sha256']
p=read(OLD/'window-plan.json');old_label=p['label'];label='lie-hc-moe-balanced-model256k-20261029-r570'
for n in ['core-case.py','walk-review.py','reference-frontiers.json','created-storage.json',
          'storage-inspect.py','window_progress.py','launch-window.py','drive-window.py','collect.py',
          'external-check.py','replay.py','observe.py','profile-review.py','review.py',
          'test-method.py','test-freeze.py']:
    (H/n).write_text((OLD/n).read_text().replace(old_label,label))
for role in ['parent','candidate']:
    (H/('expected-'+role+'.hsaco')).write_bytes((R/build['candidate_image']['path']).read_bytes())
symbol=build['candidate_kernel_symbol']
candidate=subprocess.check_output(['c++filt',symbol],text=True).strip()
assert 'HcMoeBalancedPrepareKernel('in candidate
native=candidate.replace('HcMoeBalancedPrepareKernel','HcMoeHalfIssueFenceKernel')
image={r:dict(sha256=sha(H/('expected-'+r+'.hsaco')),
              bytes=(H/('expected-'+r+'.hsaco')).stat().st_size)for r in ['parent','candidate']}
node=next(n for n in ast.parse((E/'r155-ssm-input-late/isa-compare.py').read_text()).body
          if isinstance(n,ast.FunctionDef)and n.name=='functions')
ns={'struct':struct};exec(compile(ast.Module(body=[node],type_ignores=[]),'<retained ELF function reader>','exec'),ns)
counts={role:len(ns['functions'](BUILD/('selected-'+role+'-qwen_hc.c.o')))for role in ['core','matrix']}
binding=dict(passed=True,shared_frontends=True,existing_HC_functions_exact=24,
    complete_metadata_exact=True,qualified_candidate_exact=True,unchanged_other_images=35,
    existing_C17_functions_exact=counts['core'],matrix_C17_functions_exact=counts['matrix'],
    native_host_entries_exact=19,actual_host_call_chain_verified=True,private_build_only=True,
    build_receipt_sha256=sha(receipt),control_binary_sha256=b['binaries']['captured']['sha256'],
    candidate_binary_sha256=b['binaries']['captured']['sha256'],native_hc_moe_kernel=native,
    candidate_hc_moe_kernel=candidate,expected_image=image,new_precision_narrowing=False,
    new_quantization=False,same_executable_and_path=True,process_static_C17_policy=True)
save('binding.json',binding)
for key in ['analysis_source_sha256','method_checks_sha256','predecessor','previous_registry_event',
            'previous_registry_sha256','in_place_full_model_sha256','in_place_verification_sha256',
            'historical_selected_R467_control_sha256','parent_binary_sha256','parent_hip_fatbin_sha256',
            'previous_model_comparison_plan_sha256']:
    p.pop(key,None)
p.update(schema='synapse-lie.hc-moe-balanced-model256k.v1',label=label,method_only_draft=True,
    predecessor_pending=read(PRIOR/'window-plan.json')['label'],
    predecessor_pending_plan_sha256=sha(PRIOR/'window-plan.json'),
    base_preparation_receipt=str(receipt.relative_to(R)),build_receipt_sha256=sha(receipt),
    base_acceptance_receipt='docs/development/validation/qwen-hc-moe-balanced-component-2026-10-29.json',
    control_binary_sha256=b['binaries']['captured']['sha256'],candidate_binary_sha256=b['binaries']['captured']['sha256'],
    hip_fatbin_sha256=build['shared_fatbin_sha256'],expected_image=image,
    native_hc_moe_kernel=native,candidate_hc_moe_kernel=candidate,
    selector='LIE_DIAG_HC_MOE_BALANCED',normal_selected='R509/R520',
    selected_normal_build_unchanged='build/q2-hc-moe-normal-candidate-r509',
    loaded_module_audit_sha256=sha(BUILD/'build-receipt.json'),
    loaded_module_audit_scope='R568 common C17/model build:all24selected HC functions/metadata,qualified R567balanced function/metadata,other35complete GPUimages and old C17 functions exact. Same binary/image in both arms;actual model dispatch unverified until these traces.',
    source_policy='Original Q2 GGUF and mathematical values unchanged. No payload hash,conversion,remote build,install,tuning,cleanup or MTP resumption.',
    hypothesis='Complete the required physical2K..256Kmodel envelope after R569short opposing paired signs. Reuse immutable R568and the positive R567operator;no new kernel,minimum-gain cutoff or fitted short-context threshold.',
    isolation='Same executable/path/module,physical corpus,context262273,PP2048/chunk2048/TG128,C1 AR/cache0. OFF0/ON1;two separate8Kwalk traces,two process warmups,four2K..8KABBA walks. Traced times are not throughput samples.',
    qualification=dict(preparation='R568:51host/sanitizer/entry/build-policy tests,qualified machine-body and three-client archive identity.',
        numerics='Every full128output-ID vector and physical prefix at all768warm/measured walk frontiers plus two full256K/TG1profiles;full loaded-image storage in both arms.',
        launch='Exactly46selected HC producers per2048-token chunk;5888per256Kprofile,all other phase/kernel counts and geometry equal,ordinary AR unchanged.'),
    binary_source_sha256_at_build=b['source_sha256'],source_sha256=b['source_sha256'],
    current_source_sha256=b['source_sha256'],component_verification_sha256=sha(E/'r567-hc-moe-balanced-component/verification.json'),
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
    source_has_frozen_uncommitted_qualification_updates=True)
for name in ['qwen-control','qwen-candidate']:
    p['expected_build_info'][name]=build['masked_preflight_identities']['captured']
for n in ['core-case.py','review.py','test-method.py']:
    text=(H/n).read_text().replace('LIE_DIAG_HC_MOE_ISSUE_FENCE','LIE_DIAG_HC_MOE_BALANCED')
    if n=='review.py':
        text=text.replace('synapse-lie.hc-moe-matched-model256k.v1',p['schema'])
        text=text.replace("b['existing_HC_functions_exact']==23","b['existing_HC_functions_exact']==24")
        text=text.replace("b['native_host_entries_exact']==20","b['native_host_entries_exact']==19")
        text=text.replace("b['existing_C17_functions_exact']==10","b['existing_C17_functions_exact']=="+str(counts['core']))
        text=text.replace("b['matrix_C17_functions_exact']==9","b['matrix_C17_functions_exact']=="+str(counts['matrix']))
        text=text.replace('actual_issue_fence_launches_verified','actual_balanced_launches_verified')
    elif n=='test-method.py':
        text=text.replace("q=copy.deepcopy(p);q[key]=None;reject('scope '+key,lambda:w.validate_scope(q,H/'not-created',method_only=True))","q=copy.deepcopy(p);q[key]=0 if p[key] is None else None;reject('scope '+key,lambda:w.validate_scope(q,H/'not-created',method_only=True))")
        text=text.replace("OLD=E/'r505-hc-moe-matched-model8k'","OLD=E/'r508-hc-moe-matched-model256k'")
    (H/n).write_text(text)
# Keep timing/array/storage helpers intact; only result labels describe this axis.
profile=(H/'profile-review.py').read_text().replace('issue_fence_selected','balanced_selected').replace('issue_fence_calls','balanced_calls').replace('actual_issue_fence_launch_verified','actual_balanced_launch_verified')
(H/'profile-review.py').write_text(profile)
for n in p['local_inputs']:
    if(H/n).exists():p['local_inputs'][n]=str((H/n).relative_to(R))
for n in ['qwen-control','qwen-candidate']:p['local_inputs'][n]=b['binaries']['captured']['path']
p['staged_sha256']={n:sha(R/v)for n,v in p['local_inputs'].items()}
p['staged_sizes']={n:(R/v).stat().st_size for n,v in p['local_inputs'].items()}
runner=(OLD/'window-runner.py').read_text()
scope=next(n for n in ast.parse(runner).body if isinstance(n,ast.FunctionDef)and n.name=='validate_scope')
fixed=next(n for n in scope.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='fixed'for t in n.targets))
excluded=['method_only_draft','predecessor_pending','predecessor_pending_plan_sha256','local_inputs',
          'staged_sha256','staged_sizes','source_commit','source_has_frozen_uncommitted_qualification_updates',
          'source_sha256','current_source_sha256','runner_source_sha256','launcher_sha256',
          'local_driver_sha256','external_checker_sha256']
values={k:v for k,v in p.items()if k not in excluded}
lines=runner.splitlines(keepends=True);lines[fixed.lineno-1:fixed.end_lineno]=['    fixed = '+repr(values)+'\n']
(H/'window-runner.py').write_text(''.join(lines))
for key,n in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),
              ('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[key]=sha(H/n)
save('method-draft.json',p)
for path in H.glob('*.py'):compile(path.read_text(),str(path),'exec')
print(json.dumps(dict(prepared=True,GPU_used=False,cases=len(p['cases']),same_binary=True,
                      original_function_counts=counts,normal_default_changed=False)))
