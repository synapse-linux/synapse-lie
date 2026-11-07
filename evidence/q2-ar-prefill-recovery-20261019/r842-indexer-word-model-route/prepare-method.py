# SPDX-License-Identifier: MIT
"""Reuse the retired operator keeper for four exact original-model profiles."""
import ast
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
OLD=E/'r838-indexer-word-operator';BUILD=E/'r840-indexer-word-model-build'
LABEL='lie-indexer-word-model-route-20261107-r842'
read=lambda p:json.loads(p.read_bytes())


def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def function(source,name):
    n=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef)and n.name==name)
    return ''.join(source.splitlines(keepends=True)[n.lineno-1:n.end_lineno])


def main():
    assert not(H/'method-draft.json').exists()
    design=read(E/'r841-indexer-word-model-route-preparation/analysis.json')
    assert design['passed']and design['negative_controls']==25
    prior=read(BUILD/'masked-build-plan.json');workspace=BUILD/prior['label']/'workspace'
    for name in ['launch-window.py','drive-window.py','collect.py','safe-extraction.py','replay.py']:
        (H/name).write_bytes((OLD/name).read_bytes())
    collect=(H/'collect.py').read_text().replace('per_file_bytes=8 * 1024**3, uncompressed_bytes=10 * 1024**3',
        'per_file_bytes=512 * 1024**2, uncompressed_bytes=3 * 1024**3')
    collect=collect.replace('complete_operator_outputs_collected=True','complete_model_profiles_collected=True')
    collect=collect.replace('GPU_masked=False, model_inference=False','GPU_masked=False, model_inference=True')
    (H/'collect.py').write_text(collect)
    (H/'external-check.py').write_text((OLD/'external-check.py').read_text().replace(read(OLD/'window-plan.json')['label'],LABEL))
    local={'fixture-model':design['model_binary']['path'],
        'core-case.py':str((H/'core-case.py').relative_to(R)),
        'review.py':str((H/'review.py').relative_to(R)),
        'indexer-word-model-trace.py':'tools/qualification/indexer-word-model-trace.py',
        'reference-census.json':str((E/'r841-indexer-word-model-route-preparation/oracle-attempt1/reference-census.json').relative_to(R)),
        'storage-inspect.py':str((E/'r785-attention-uniform-keys-normal-model256k/storage-inspect.py').relative_to(R)),
        'tokens.json':design['tokens']['path']}
    for role,v in design['expected_images'].items():
        assert sha(R/v['path'])==v['sha256'];local['expected-'+role+'.hsaco']=v['path']
    assert sha(R/local['fixture-model'])==design['model_binary']['sha256']
    old785=read(E/'r785-attention-uniform-keys-normal-model256k/window-plan.json')
    identities={};prefix={}
    references={8192:E/'r822-q8-compatible-model256k/lie-q8-compatible-model256k-20261106-r822/0-profile-control-8192.jsonl',
        262144:E/'r785-attention-uniform-keys-normal-model256k/lie-q2-attention-uniform-keys-normal-model256k-20261106-r785/0-profile-control-262144.jsonl'}
    for depth,path in references.items():
        rows=[json.loads(l)for l in path.read_text().splitlines()]
        identities[str(depth)]=rows[0];prefix[str(depth)]=next(x['physical_ids_sha256']for x in rows if x['event']=='input')
    sdk=[dict(x)for x in prior['installed_files']]
    sdk.extend([dict(path=old785['profiler_path'],sha256=old785['profiler_sha256']),
        dict(path='/opt/rocm/lib/librocprofiler-sdk-roctx.so.1.1.0',sha256='20c1ebbf192ca94a8801d8cc2752021e597983d179fa00f512ab8626045c561a')])
    p=dict(schema='synapse-lie.indexer-word-model-route.v1',label=LABEL,
        boot_id=prior['boot_id'],registry_path=prior['registry_path'],model_assets=prior['model_assets'],
        model_path=prior['model_assets']['qwen']['path'],normal_cache=old785['normal_cache'],
        method_only_draft=True,predecessor_pending=prior['label'],
        lease_policy='owner-waived-five-fds',leases=[],ports=[],
        authorization='Standing owner .157 optimization authorization;GLM off,owner waived FDs/ports. Four bounded original-Q2 diagnostic profiles,then strong closure/release and independent external scans. No build/install/tuning/conversion/model hash/cleanup/default change/future grant.',
        cases=[s['name']for s in design['diagnostic_case_design']],case_specs=design['diagnostic_case_design'],
        case_seconds={s['name']:900 for s in design['diagnostic_case_design']},per_command_seconds=900,
        whole_seconds=4800,review_seconds=600,cpu_limit_mc=100000,
        min_disk_free_bytes=32*1024**3,min_memory_available_kib=16*1024**2,
        runtime_min_memory_available_kib=8*1024**2,installed_files=sdk,
        local_inputs=local,staged_sha256={n:sha(R/f)for n,f in local.items()},
        staged_sizes={n:(R/f).stat().st_size for n,f in local.items()},
        fixture_names=['fixture-model','fixture-model'],
        preflight_identities={'fixture-model':read(workspace/'build/masked-captured.stdout')},
        expected_identity=identities,input_prefix_sha256=prefix,
        expected_images={n:dict(sha256=v['sha256'],bytes=(R/v['path']).stat().st_size)for n,v in design['expected_images'].items()},
        fixed_environment=old785['fixed_environment'],profiler_path=old785['profiler_path'],
        profiler_sha256=old785['profiler_sha256'],model_inference=True,same_binary=True,
        normal_default_changed=False,normal_selected='R757',MTP_optimization_paused=True,
        performance_assessed=False,quality_assessed=False,future_grant=False,
        archive_limits=dict(per_file_bytes=512*1024**2,total_collected_bytes=3*1024**3),
        numerical_contract='Unchanged F32 scores/F16 keys/stable lowest-index ties;exact word masks already qualified by R838. Only final512 queries at256K select word mark;other shapes and AR remain native.',
        hypothesis='Verify actual original-model selection of12word marks at256K and complete8K/AR fallback;no throughput claim from profiler.',
        source_sha256={f:sha(R/f)for f in local.values()if Path(f).suffix=='.py'},
        build_proof_sha256=sha(workspace/'build/build-receipt.json'))
    source=(OLD/'window-runner.py').read_text()
    body=function(source,'stage_bundle');at=body.index('    if set(expected) != ');end=body.index(':\n',at)
    source=source.replace(body,body[:at]+'    if set(expected) != '+repr(set(local))+body[end:])
    body=function(source,'precheck')
    source=source.replace(body,body.replace('    return raw',
        '    for row in p["installed_files"]:\n        path=Path(row["path"])\n        if sha_file(path)!=row["sha256"] or ("bytes"in row and path.stat().st_size!=row["bytes"]):\n            raise RuntimeError("Installed SDK identity changed: "+str(path))\n    return raw'))
    source=source.replace('Whole synthetic fixture process including output checks; not model throughput',
        'Whole original-model diagnostic process including loading,profiling and checks;not unprofiled throughput')
    body=function(source,'validate_preflight')
    source=source.replace(body,'def validate_preflight(info,name):\n    expected='+repr(p['preflight_identities'])+'\n    if name not in expected or info!=expected[name]:raise RuntimeError("model client identity differs")\n')
    body=function(source,'validate_scope')
    expected={k:v for k,v in p.items()if k not in ['predecessor_pending','method_only_draft']}
    source=source.replace(body,'def validate_scope(p,root,method_only=False):\n'
        '    def same(a,b):\n        return type(a)is type(b)and (a.keys()==b.keys()and all(same(a[k],b[k])for k in a)if isinstance(a,dict)else len(a)==len(b)and all(same(x,y)for x,y in zip(a,b))if isinstance(a,list)else a==b)\n'
        '    expected='+repr(expected)+'\n'
        '    if root.exists()or any(k not in p or not same(p[k],v)for k,v in expected.items()):raise RuntimeError("frozen model-profile scope differs")\n'
        '    if not method_only and(p.get("predecessor_pending")or p.get("method_only_draft")is not False):raise RuntimeError("draft cannot admit")\n')
    body=function(source,'main')
    changed=body.replace("for name in p['fixture_names']:","for preflight_index,name in enumerate(p['fixture_names']):")
    changed=changed.replace("[str(root / name), '--build-info'], env=masked,",
        "[str(root / name), '--suite','core','--build-info'], env=dict(masked,LIE_DIAG_INDEXER_WORD_MARK=str(preflight_index)),")
    changed=changed.replace("name + '-preflight.log'","name + f'-{preflight_index}-preflight.log'")
    changed=changed.replace('preflights[name] = check.returncode',"preflights[str(preflight_index)+'-'+name] = check.returncode")
    assert changed!=body;source=source.replace(body,changed)
    (H/'window-runner.py').write_text(source)
    for field,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:p[field]=sha(H/name)
    (H/'method-draft.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
    print(json.dumps(dict(passed=True,GPU_used=False,model_processes=4,new_builds=0,staged_files=len(local))))


if __name__=='__main__':main()
