# SPDX-License-Identifier: MIT
"""Prepare normal automatic SSM delivery using the retained short-model method."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
O=E/'r586-ssm-q8-buffer-normal8k';C=E/'r622-ssm-lds-colour-model8k'
P=E/'r627-ssm-lds-layout-normal-preparation'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
b=read(P/'build-receipt.json');prepared=read(P/'result.json')
assert read(P/'preparation-check.json')['passed'] and prepared['CTests']['total']==80
assert b['qualified_R623_candidate_full_function_and_metadata_exact']
assert b['private_model_entry_wrapper_absent'] and b['shared_bench_server_captured_fatbin']
control=read(E/'r584-ssm-q8-buffer-normal-preparation/build-receipt.json')
candidate=read(C/'build-receipt.json')
old=read(O/'window-plan.json');p=read(O/'method-draft.json')
label='lie-ssm-lds-layout-normal8k-20261030-r628'
old_schema='synapse-lie.ssm-q8-buffer-normal8k.v1'
schema='synapse-lie.ssm-lds-layout-normal8k.v1'
for name in ('core-case.py','walk-review.py','storage-inspect.py','window_progress.py',
             'created-storage.json','reference-frontiers.json','window-runner.py',
             'profile-review.py','review.py','test-method.py'):
    source=(O/name).read_text().replace(old_schema,schema)
    source=source.replace('control_is_saved_selected_R509','control_is_saved_selected_R584')
    source=source.replace('original_C17_owner_archives_reused_exact','unrelated_C17_owner_archive_members_preserved')
    source=source.replace('actual_buffer_ssm_launch','actual_lds_layout_ssm_launch')
    if name=='core-case.py':
        source=source.replace("env['LIE_DIAG_SSM_Q8_BUFFER']='0'", "env['LIE_DIAG_SSM_Q8_BUFFER']='0'\n env['LIE_DIAG_SSM_LDS_COLOUR']='0'")
    if name=='review.py':
        source=source.replace("LIE_DIAG_SSM_Q8_BUFFER='0',LC_ALL", "LIE_DIAG_SSM_Q8_BUFFER='0',LIE_DIAG_SSM_LDS_COLOUR='0',LC_ALL")
    (H/name).write_text(source)
for name in ('launch-window.py','drive-window.py','collect.py','replay.py','observe.py','external-check.py'):
    source=(C/name).read_text().replace(read(C/'window-plan.json')['label'],label)
    (H/name).write_text(source)
p.update(label=label,schema=schema,method_only_draft=True,
    hypothesis='Deliver the accepted R623 K32-dependent LDS layout through the canonical normal C17/model entry,without private wrapper or environment enablement;same qualified numerical function,charge complete normal client overhead.',
    isolation='Saved selected normal R584 versus canonical normal R627;C1AR/noMTP,PP2048/chunk2048/TG128,2/4/6/8K ABBA plus two8K/TG1profiles and two full process warmups;both private SSM overrides OFF.',
    base_acceptance_receipt='docs/development/validation/qwen-ssm-lds-colour-model256k-2026-10-30.json',
    base_preparation_receipt='docs/development/validation/qwen-ssm-lds-layout-normal-preparation-r627-2026-10-30.json',
    base_preparation_receipt_sha256=sha(P/'result.json'),
    build_receipt_sha256=sha(P/'build-receipt.json'),
    component_verification_sha256=sha(R/'docs/development/validation/qwen-ssm-lds-colour-model256k-2026-10-30.json'),
    binary_source_sha256_at_build={'control':control['source_sha256'],'candidate':b['source_sha256']},
    current_source_sha256=prepared['source_sha256'],source_sha256=prepared['source_sha256'],
    control_binary_sha256=control['binaries']['captured']['sha256'],
    candidate_binary_sha256=b['binaries']['captured']['sha256'],
    control_hip_fatbin_sha256=control['shared_fatbin_sha256'],hip_fatbin_sha256=b['shared_fatbin_sha256'],
    expected_image={role:dict(bytes=(R/pin['path']).stat().st_size,sha256=pin['sha256']) for role,pin in [('parent',control['normal_image']),('candidate',b['numerical_image'])]},
    control_is_saved_selected_R584=True,selected_normal_build_unchanged='build/q2-ssm-q8-buffer-normal-r584',
    selector='Normal optimized-gfx1151 C17 exact2048-row LDS layout plan;checked spans and alignment;native/buffer fallback;both private environment overrides OFF.',
    qualification=dict(preparation='R627:80CPU/sanitizer tests,10production source-binding cases,exact accepted candidate/all25native functions and35other GPUimages;common bench/server archives and no private wrapper.',
        numerics='Retained complete R621 arrays/FP64/graph qualification and R623full256Kmodel/IDs;current80tests and full numerical function equality. Verify all24full128-IDwalk outputs,twoTG1outputs and every physical prefix.',
        launch='Exactly36SSMprojections and36boundaries per2048chunk;144each/profile. Normal R584 executes buffer,normal R627 executes coloured variant with both private overrides OFF;other geometries and AR unchanged.'),
    predecessor_pending=read(E/'r626-hc-down-buffer-component/window-plan.json')['label'],
    predecessor_pending_plan_sha256=sha(E/'r626-hc-down-buffer-component/window-plan.json'),
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
    full256K_comparison_reused_from='docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-LDS-COLOUR-MODEL256K-R623.md',
    prior_unstarted_method=None)
p.pop('control_is_saved_selected_R509',None);p.pop('predecessor',None)
for key,symbol in [('native_ssm_kernel',candidate['graph_symbols']['parent']),('candidate_ssm_kernel',candidate['graph_symbols']['candidate']),('boundary_ssm_kernel',candidate['graph_symbols']['boundary'])]:
    p[key]=subprocess.check_output(['c++filt',symbol],text=True).strip()
binding=dict(passed=True,shared_frontends=True,normal_product_prepared=True,
    accepted_numerical_functions_and_metadata_exact=True,other35_complete_GPU_images_exact=True,
    unrelated_C17_owner_archive_members_preserved=True,
    normal_has_no_private_environment_override=True,actual_host_call_chain_verified=True,
    control_is_saved_selected_R584=True,complete_model_overhead_included=True,
    control_binary_sha256=p['control_binary_sha256'],candidate_binary_sha256=p['candidate_binary_sha256'],
    build_receipt_sha256=p['build_receipt_sha256'],new_precision_narrowing=False,new_quantization=False,
    **{k:p[k] for k in ('native_ssm_kernel','candidate_ssm_kernel','boundary_ssm_kernel','expected_image')})
(H/'binding.json').write_text(json.dumps(binding,indent=2)+'\n')
inputs={'tokens.json':p['local_inputs']['tokens.json']}
for name in ('core-case.py','walk-review.py','profile-review.py','review.py','storage-inspect.py','window_progress.py','created-storage.json','reference-frontiers.json','binding.json'):
    inputs[name]=str((H/name).relative_to(R))
inputs.update({'qwen-control':control['binaries']['captured']['path'],'qwen-candidate':b['binaries']['captured']['path'],
    'expected-parent.hsaco':control['normal_image']['path'],'expected-candidate.hsaco':b['numerical_image']['path']})
assert len(inputs)==14
p.update(local_inputs=inputs,staged_sha256={n:sha(R/f) for n,f in inputs.items()},
    staged_sizes={n:(R/f).stat().st_size for n,f in inputs.items()},
    expected_build_info={'qwen-control':json.loads(control['masked_preflight_identities']['captured']),
        'qwen-candidate':json.loads((P/'masked-captured.log').read_bytes())})
path=H/'window-runner.py';source=path.read_text();tree=ast.parse(source)
node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='validate_scope')
fixed=next(n for n in node.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='fixed' for t in n.targets))
keys=ast.literal_eval(fixed.value)
keys.pop('control_is_saved_selected_R509',None)
keys['control_is_saved_selected_R584']=True
lines=source.splitlines(keepends=True)
lines[fixed.lineno-1:fixed.end_lineno]=['    fixed = '+repr({k:p[k] for k in keys})+'\n']
path.write_text(''.join(lines))
for key,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[key]=sha(H/name)
(H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
print(json.dumps(dict(prepared=True,GPU_started=False,normal_automatic_delivery=True,cases=p['cases'],saved_R584_control=True,normal_R627_candidate=True)))
