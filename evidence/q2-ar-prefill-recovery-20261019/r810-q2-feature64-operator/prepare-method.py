# SPDX-License-Identifier: MIT
"""Bind the saved Q2 binary to one complete GPU operator qualification."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent
ROOT=H.parents[2]
E=H.parent
OLD=E/'r806-q8-generic-cu-operator'
BUILD=E/'r809-q2-feature64-link'
LABEL='lie-q2-feature64-operator-20261106-r810'


def sha(path):
    with Path(path).open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_bytes())


def function(source,name):
    node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)and n.name==name)
    return ''.join(source.splitlines(keepends=True)[node.lineno-1:node.end_lineno])


def replace(source,name,new):return source.replace(function(source,name),new.rstrip()+'\n')


def main():
    assert not(H/'method-draft.json').exists()
    prior,verified=read(BUILD/'masked-build-plan.json'),read(BUILD/'verification.json')
    run=BUILD/prior['label'];W=run/'workspace'
    assert verified['passed']and verified['external_passed']and verified['artifact_hashes_verified']==1008
    strong,release=read(run/'strong-closure.json'),read(run/'release.json')
    assert strong['passed']and release['passed']and release['future_grant']is False
    assert sha(run/'strong-closure.json')==verified['strong_sha256']==release['strong_closure_sha256']
    assert sha(run/'release.json')==verified['release_sha256']
    for name,digest in strong['artifact_hashes'].items():assert sha(run/name)==digest,name
    proof,review=read(W/'build/build-receipt.json'),read(run/'independent-review.json')
    assert proof['passed']and review['passed']and proof['retained_actual_CTests']==8 and proof['actual_new_numerical_compilations']==0
    assert not proof['selected_native_recompiled']and not proof['sentinel_linked']
    local_audit=read(BUILD/'analysis.json')
    assert local_audit['passed']and local_audit['descriptor_controls_preserve_numerics']
    for name,digest in local_audit['source_sha256'].items():assert sha(ROOT/name)==digest
    binary=W/proof['binary']['path']
    assert sha(binary)==proof['binary']['sha256']==review['binary_sha256']==local_audit['qualifier_binary_sha256']
    local={'fixture-numerical':str(binary.relative_to(ROOT)),
        'core-case.py':str((H/'core-case.py').relative_to(ROOT)),
        'review.py':str((H/'review.py').relative_to(ROOT))}
    readers=['review-q2-feature64.py','review-q2-code-reuse.py','q2-array-oracle.py','review-attention-mask-union-run.py']
    for name in readers:
        path='tools/qualification/'+name
        assert sha(ROOT/path)==sha(W/path),name
        local[name]=path
    images={}
    for role,prefix,key,threads,grid in [('parent','native-routed','native',256,20),('candidate','candidate','candidate',128,40)]:
        path=W/('inputs/'+prefix+'.hsaco')
        row=proof['roles'][key]
        assert sha(path)==row['image_sha256']
        display=subprocess.check_output(['c++filt',row['symbol']],text=True).strip()
        assert display!=row['symbol']
        images[role]=dict(bytes=path.stat().st_size,sha256=sha(path),symbol=row['symbol'],display_name=display)
        local['expected-'+role+'.hsaco']=str(path.relative_to(ROOT))
    staged_sha={name:sha(ROOT/path)for name,path in local.items()}
    staged_sizes={name:(ROOT/path).stat().st_size for name,path in local.items()}
    child_names=['fixture',*readers,'expected-parent.hsaco','expected-candidate.hsaco']
    child_sha={name:staged_sha['fixture-numerical'if name=='fixture'else name]for name in child_names}
    child_sizes={name:staged_sizes['fixture-numerical'if name=='fixture'else name]for name in child_names}
    numeric=dict(operator='q2-feature64',target='gfx1151',m=2560,logical_k=640,physical_k=768,
        tile_rows=48,borrowed_arguments=12,fixture_binary_sha256=staged_sha['fixture-numerical'],images=images,
        graph_geometry_by_arm=dict(parent=dict(grid=[20,657,1],threads=256),candidate=dict(grid=[40,657,1],threads=128)))
    child=dict(schema='synapse-lie.q2-feature64-component.v1',cases=['fixture'],operator='q2-feature64',reference='native',
        fixture_argv=['./fixture','--qualify','arrays.bin.gz'],staged_sha256=child_sha,staged_sizes=child_sizes,
        numerical_contract=numeric,future_grant=False,model_inference=False,quality_assessed=False,
        normal_default_changed=False,mask_sha256={})
    spec=importlib.util.spec_from_file_location('source_bound_Q2_reader',ROOT/'tools/qualification/review-q2-feature64.py')
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    reader.check_contract(child)
    p=copy.deepcopy(read(OLD/'window-plan.json'))
    for key in ['analysis_source_sha256','previous_registry_event','previous_registry_sha256','predecessor',
        'method_checks_sha256','loaded_reader_verification_sha256']:
        p.pop(key,None)
    p.update(schema='synapse-lie.q2-feature64-operator-window.v1',label=LABEL,method_only_draft=True,
        predecessor_pending=prior['label'],predecessor_pending_plan_sha256=sha(BUILD/'masked-build-plan.json'),
        local_inputs=local,staged_sha256=staged_sha,staged_sizes=staged_sizes,
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=ROOT).strip(),
        preflight_identities={'fixture-numerical':read(W/'build/masked-build-info.stdout')},
        child_plans={'numerical':child},child_plan_sha256={'numerical':hashlib.sha256((json.dumps(child,sort_keys=True,indent=2)+'\n').encode()).hexdigest()},
        loaded_images={'numerical':{role:dict(bytes=row['bytes'],sha256=row['sha256'])for role,row in images.items()}},
        case_image_files={role:'expected-'+role+'.hsaco'for role in images},
        expected_image_sha256={'expected-'+role+'.hsaco':row['sha256']for role,row in images.items()},
        installed_files=prior['installed_files'],boot_id=prior['boot_id'],model_assets=prior['model_assets'],registry_path=prior['registry_path'],
        fixture_argv={'numerical':['./fixture','--qualify','arrays.bin.gz']},CPU_review_requires=['numpy'],
        archive_limits=dict(compressed_bytes=8*1024**3,total_collected_bytes=10*1024**3),min_disk_free_bytes=32*1024**3,
        operation_contract=dict(variant_axis='Feature ownership BM128/block256 to BM64/block128 only',wave=32,
            full_array_pairs=33,fp64_witnesses=1056,graph_replays=3,timing_rows=16,arguments=12,
            original_Q2_K_encoded_bytes=True,logical_K640_physical_K768=True,BN48_BK2=True,
            arithmetic_changed=False,new_precision_narrowing=False,native_control_exact=True,original_weights_read=False),
        numerical_contract=dict(exactness_class='exact-to-native-bits',pair_abs=0,pair_rel=0,
            full_array_and_guards=True,encoded_FP64_witnesses=1056,graph_changed_input_replays=3,no_model_quality_claim=True),
        comparison_contract=dict(scope='Complete Q2 routed consumer over synthetic original-format bytes; not model PP/TG',
            routes=['eager_stream_sync_wall_conditioned2'],patterns=[7,8],rounds_per_pattern=8,warmup_rounds=2,
            measured_pairs_per_pattern=6,conditioning_calls_per_arm=2,measured_calls_per_arm=8,
            alternating_AB_BA=True,all_samples_retained=True,minimum_gain_threshold=None,model_gate_before_promotion=True),
        image_role_purpose={'numerical':'Imported selected native image and exact saved BM64 private image; sentinel excluded'},
        build_proof_sha256=sha(W/'build/build-receipt.json'),saved_image_control_audit_sha256=sha(BUILD/'analysis.json'),
        raw_array_collection='All33complete pairs,3806766372uncompressed bytes incl headers; collect compressed originals and FP64 witnesses',
        hypothesis='Partition unchanged Q2_K down feature ownership across four instead of eight wave32 groups. Less LDS but more activation requests/VGPR; measure complete consumer before normal selection.',
        authorization='Standing owner .157 optimization authorization; one bounded synthetic Q2 operator comparison,CPU100C,owner-waived FDs/ports. No rebuild,model inference/payload hash,conversion,install,tuning,cleanup,deployment,normal promotion or future grant.')
    p['source_sha256']={path:sha(ROOT/path)for path in local.values()if Path(path).suffix=='.py'}
    for name in ['launch-window.py','drive-window.py','safe-extraction.py']:(H/name).write_bytes((OLD/name).read_bytes())
    collect=(OLD/'collect.py').read_text().replace('per_file_bytes=1024**3, uncompressed_bytes=2 * 1024**3','per_file_bytes=8 * 1024**3, uncompressed_bytes=10 * 1024**3')
    (H/'collect.py').write_text(collect)
    (H/'external-check.py').write_text((OLD/'external-check.py').read_text().replace(read(OLD/'window-plan.json')['label'],LABEL))
    source=(OLD/'window-runner.py').read_text()
    body=function(source,'stage_bundle');at=body.index('    if set(expected) != ');end=body.index(':\n',at)
    source=replace(source,'stage_bundle',body[:at]+'    if set(expected) != '+repr(set(local))+body[end:])
    body=function(source,'validate_scope')
    node=next(n for n in ast.parse(body).body[0].body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='expected'for t in n.targets))
    expected={key:p[key]for key in sorted(ast.literal_eval(node.value))}
    at=body.index('    expected=');end=body.index('\n',at)
    source=replace(source,'validate_scope',body[:at]+'    expected='+repr(expected)+body[end:])
    source=replace(source,'validate_preflight','def validate_preflight(info,name):\n    expected='+repr(p['preflight_identities'])+'\n    if name not in expected or info!=expected[name]:raise RuntimeError("fixture identity differs")')
    (H/'window-runner.py').write_text(source.rstrip()+'\n')
    test=(OLD/'test-method.py').read_text().replace("OLD=H.parent/'r777-attention-uniform-keys-component'","OLD=H.parent/'r806-q8-generic-cu-operator'")
    anchor="    dummy=failed/'fixture-numerical';dummy.write_text"
    assert test.count(anchor)==1
    test=test.replace(anchor,"    for name in plan['child_plans']['numerical']['staged_sha256']:\n        if name not in ('fixture',*plan['case_image_files'].values()):(failed/name).write_bytes(b'CPU-only-reader-placeholder')\n"+anchor)
    (H/'test-method.py').write_text(test)
    for field,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[field]=sha(H/name)
    (H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
    print(json.dumps(dict(prepared=True,GPU_used=False,staged_files=len(local),full_array_pairs=33,fp64_witnesses=1056,
        actual_new_builds=0,timing_rows=16,array_raw_bytes=3806766372,future_grant=False)))


if __name__=='__main__':main()
