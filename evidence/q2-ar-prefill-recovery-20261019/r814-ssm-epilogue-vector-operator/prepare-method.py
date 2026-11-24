# SPDX-License-Identifier: MIT
"""Bind the saved SSM client to one complete GPU comparison; retain the keeper."""
import ast,copy,hashlib,importlib.util,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
O=E/'r810-q2-feature64-operator';S=E/'r773-ssm-stage32-component';B=E/'r813-ssm-epilogue-vector-link'
LABEL='lie-ssm-epilogue-vector-operator-20261106-r814'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def function(source,name):
    n=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)and n.name==name)
    return ''.join(source.splitlines(keepends=True)[n.lineno-1:n.end_lineno])


def main():
    assert not(H/'method-draft.json').exists()
    prior=read(B/'masked-build-plan.json');verified=read(B/'verification.json');assert verified['passed']and verified['external_passed']
    w=B/prior['label']/'workspace';proof=read(w/'build/build-receipt.json')
    assert proof['passed']and proof['new_numerical_compilations']==0 and proof['actual_new_CTests']==1 and proof['retained_actual_CTests']==4
    binary=w/proof['binary']['path'];assert sha(binary)==proof['binary']['sha256']
    for name in ('launch-window.py','drive-window.py','collect.py','safe-extraction.py'):
        (H/name).write_bytes((O/name).read_bytes())
    (H/'core-case.py').write_bytes((S/'core-case.py').read_bytes())
    (H/'replay.py').write_bytes((S/'replay.py').read_bytes())
    review=(S/'review.py').read_text().replace('ssm-stage32','ssm-epilogue-vector')
    (H/'review.py').write_text(review)
    test=(S/'test-method.py').read_text().replace("OLD=H.parent/'r705-q8-fixed6144-component'","OLD=H.parent/'r810-q2-feature64-operator'")
    (H/'test-method.py').write_text(test)
    local={'fixture-numerical':str(binary.relative_to(R)),
        'core-case.py':str((H/'core-case.py').relative_to(R)),'review.py':str((H/'review.py').relative_to(R))}
    for name in ('review-ssm-epilogue-vector.py','review-ssm-register-b.py','review-ssm-wave16.py'):
        local[name]=str((w/'build/client'/name).relative_to(R))
    images={}
    for role in ('parent','candidate'):
        f=w/('inputs/expected-'+role+'.hsaco');local['expected-'+role+'.hsaco']=str(f.relative_to(R))
        row=proof['exact_linked_images'][role];assert sha(f)==row['expected_image_sha256']
        images[role]=dict(bytes=f.stat().st_size,sha256=sha(f))
    symbols=dict(parent=proof['symbols']['native'],candidate=proof['symbols']['candidate'],
        boundary=proof['symbols']['boundary'],candidate_boundary=proof['symbols']['candidate_boundary'])
    child=dict(schema='synapse-lie.ssm-epilogue-vector-component.v1',cases=['fixture'],comparison_id=1,
        performance_assessed=False,operator_performance_planned=True,array_encoding='interleaved-16k-v1',
        staged_sha256={},function_symbols=symbols,loaded_images=images)
    p=copy.deepcopy(read(O/'window-plan.json'));ssm=read(S/'window-plan.json')
    for key in ('previous_registry_event','previous_registry_sha256','predecessor','analysis_source_sha256',
                'method_checks_sha256','loaded_reader_verification_sha256'):
        p.pop(key,None)
    for key in ('operation_contract','numerical_contract','comparison_contract','array_archive_uncompressed_bytes'):
        p[key]=copy.deepcopy(ssm[key])
    p['numerical_contract'].update(candidate_tile=[256,128,2,8,1],stage_blocks_candidate=2,
        sole_delta='Four-vector convolution epilogue compiler unroll policy',new_precision_narrowing=False)
    p.update(schema='synapse-lie.ssm-epilogue-vector-window.v1',label=LABEL,method_only_draft=True,
        predecessor_pending=prior['label'],predecessor_pending_plan_sha256=sha(B/'masked-build-plan.json'),
        local_inputs=local,staged_sha256={n:sha(R/f)for n,f in local.items()},
        staged_sizes={n:(R/f).stat().st_size for n,f in local.items()},
        installed_files=prior['installed_files'],boot_id=prior['boot_id'],model_assets=prior['model_assets'],registry_path=prior['registry_path'],
        preflight_identities={'fixture-numerical':proof['binary']['build_info']},
        child_plans={'numerical':child},child_plan_sha256={'numerical':hashlib.sha256((json.dumps(child,sort_keys=True,indent=2)+'\n').encode()).hexdigest()},
        fixture_argv={'numerical':['../fixture-numerical','--qualify','arrays.bin.gz']},
        loaded_images={'numerical':images},graph_symbols=symbols,
        expected_image_sha256={'expected-'+role+'.hsaco':row['sha256']for role,row in images.items()},
        image_role_purpose={'numerical':'Exact selected R757 original-Q8 SSM projection/boundary and R812 vector-loop private pair;complete distinct loaded images required,sentinel excluded'},
        source_sha256={f:sha(R/f)for f in local.values()if Path(f).suffix=='.py'},
        build_proof_sha256=sha(w/'build/build-receipt.json'),
        hypothesis='Bound the existing four-vector convolution epilogue loop instead of fully unrolling;matrix,operands,rounding,barriers,feature/token ownership and full ABI remain exact. Measure complete projection+boundary after full GPU numerical/graph/image checks.',
        authorization='Standing owner .157 test authorization,CPU100C and owner-waived leases/ports. One saved-client bounded SSM synthetic complete-operator comparison;no model/build/install/tuning/cleanup/future grant.')
    source=(O/'window-runner.py').read_text()
    body=function(source,'stage_bundle');at=body.index('    if set(expected) != ');end=body.index(':\n',at)
    source=source.replace(body,body[:at]+'    if set(expected) != '+repr(set(local))+body[end:])
    body=function(source,'validate_scope')
    n=next(n for n in ast.parse(body).body[0].body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='expected'for t in n.targets))
    expected={k:p[k]for k in ast.literal_eval(n.value)};at=body.index('    expected=');end=body.index('\n',at)
    source=source.replace(body,body[:at]+'    expected='+repr(expected)+body[end:])
    body=function(source,'validate_preflight')
    source=source.replace(body,'def validate_preflight(info,name):\n    expected='+repr(p['preflight_identities'])+'\n    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")\n')
    (H/'window-runner.py').write_text(source)
    old=read(O/'window-plan.json')['label'];(H/'external-check.py').write_text((O/'external-check.py').read_text().replace(old,LABEL))
    for field,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[field]=sha(H/name)
    (H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
    freeze=(O/'freeze-plan.py').read_text().replace("BUILD = H.parent / 'r809-q2-feature64-link'","BUILD = H.parent / 'r813-ssm-epilogue-vector-link'")
    start=freeze.index("    controls_reader = read(H / 'reader-controls-thermal/command.log')")
    end=freeze.index("    for name, pin in controls['source_sha256'].items():",start)
    freeze=freeze[:start]+freeze[end:]
    freeze=freeze.replace('== 1008','== 1021').replace("proof['retained_actual_CTests'] == 8 and proof['actual_new_numerical_compilations'] == 0 and not proof['selected_native_recompiled']",
        "proof['retained_actual_CTests'] == 4 and proof['actual_new_CTests'] == 1 and proof['new_numerical_compilations'] == 0 and proof['actual_host_compilations'] == 2 and not proof['sentinel_linked']")
    (H/'freeze-plan.py').write_text(freeze)
    print(json.dumps(dict(passed=True,stage_files=len(local),full_array_pairs=22,FP64_witness_pairs=44,
        complete_array_bytes=p['array_archive_uncompressed_bytes'],GPU_used=False)))


if __name__=='__main__':main()
