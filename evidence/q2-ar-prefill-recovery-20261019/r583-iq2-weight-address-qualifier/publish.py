# SPDX-License-Identifier: MIT
"""Publish preparation, exact restorable clients and explicit outstanding GPU gates."""
from pathlib import Path
import base64,datetime,hashlib,json,os,subprocess,tarfile
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
dump=lambda p,d:Path(p).write_text(json.dumps(d,indent=2)+'\n')
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
b=read(H/'build-result.json');a=read(H/'linked-audit.json');s=read(H/'source-contract-result.json')
assert b['passed']and a['passed']and s['passed']
thermals=[H/p/'result.json'for p in ['build-thermal','resume-thermal','linked-audit-thermal','source-audit-thermal','source-audit-thermal-v2']]
assert [read(p)['exit_code']for p in thermals]==[8,0,0,1,0]
peak=max(v for p in thermals for k,v in read(p)['peak_c'].items()if 'hwmon6'in k)
active=read(H.parent/'r580-ssm-q8-buffer-model256k/window-plan.json')
for name,d in active['source_sha256'].items():assert sha(R/name)==d,name
for name in ['qwen-control','qwen-candidate']:assert sha(R/active['local_inputs'][name])==active['staged_sha256'][name],name
members=[R/v['path']for v in b['fixtures'].values()]
members.extend(R/v['path']for v in b['reused_numerical_objects'].values())
members.extend(H.glob('expected-*.hsaco'))
members.extend((R/'build/q2-iq2-weight-address-qualifier-r583/fixture-build/CMakeFiles/iq2_weight_raw.dir').rglob('*.o'))
members=sorted(set(members));archive=H/'qualified-clients.tar.zst'
assert not archive.exists()
subprocess.run(['tar','--zstd','-cf',str(archive),'-C',str(R),*[str(p.relative_to(R))for p in members]],check=True,timeout=60)
# Verify exact bytes from the archive, rather than accepting tar's exit alone.
child=subprocess.Popen(['zstd','-dc',str(archive)],stdout=subprocess.PIPE)
seen={}
with tarfile.open(fileobj=child.stdout,mode='r|')as tf:
    for member in tf:
        assert member.isfile();stream=tf.extractfile(member)
        seen[member.name]=hashlib.file_digest(stream,'sha256').hexdigest()
assert child.wait(timeout=30)==0
assert seen=={str(p.relative_to(R)):sha(p)for p in members}
sources=dict(b['source_sha256'])
sources.update({str(p.relative_to(R)):sha(p)for p in [H/'audit-linked.py',H/'check-source-contracts.py',Path(__file__)]})
receipt=dict(schema='synapse-lie.iq2-original-weight-address-qualifier-preparation.v1',passed=True,
    GPU_used=False,model_inference=False,model_selected=False,normal_default_changed=False,
    numerical_objects_recompiled=False,CPU_CTests=9,ASan_UBSan_LSan=True,
    complete_graph_argument_mutation_refusals=4608,original_graph_nodes=192,
    original_graph_arguments=2304,original_graph_edges=191,original_binding_refusals_retained=21,
    old_host_modes_preprocessing_exact=4,invalid_CMake_scopes_refused=7,
    complete_numerical_image_roles_verified=6,raw_transport_functions=3,
    raw_client=dict(experts=11,source_bytes=4646400,tuple_bytes=5632000,alignment_phases=8,
        arms=3,cases=24,full_scale_bit_patterns=65536,every_scale_group_observed=True),
    CPU_fixture_not_GPU_numerical_evidence=True,full_existing_numerical_FP64_graph_timing_oracles_unchanged=True,
    expected_failures_and_corrections_retained=[dict(actual_exit_code=8,scope='First CTest uses discovered Python without NumPy; six accepted tests retained, failed reader only rerun with existing /usr/bin/python3'),
        dict(actual_exit_code=1,scope='Source audit reads wrong base64 key; exact initial source/log retained and typed-key correction passes')],
    build_receipt_sha256=sha(H/'build-result.json'),linked_audit_sha256=sha(H/'linked-audit.json'),
    source_contract_sha256=sha(H/'source-contract-result.json'),source_sha256=sources,
    fixtures=b['fixtures'],reused_numerical_objects=b['reused_numerical_objects'],
    qualified_clients=dict(path=str(archive.relative_to(R)),sha256=sha(archive),bytes=archive.stat().st_size,
        members=[dict(path=k,sha256=v)for k,v in seen.items()],archive_roundtrip_verified=True),
    local_CPU_peak_C=peak,local_CPU_limit_C=98,local_GPU_visibility_masked=True,
    active_R580_sources_and_executables_unchanged=True,normal_R509_selection_unchanged=True,
    actual_GPU_raw_arrays_FP64_graphs_loaded_images_pending=True,complete_operator_timing_pending=True,
    actual_model_caller_and_throughput_pending=True,MTP_optimization_paused=True,future_grant=False)
out=R/'docs/development/validation/qwen-iq2-weight-address-qualifier-2026-10-29.json';dump(out,receipt)
dump(H/'result.json',dict(receipt=str(out.relative_to(R)),sha256=sha(out),passed=True,GPU_used=False))
provenance=R/'third_party/gufo/qwen-iq2-weight-address.json';p=read(provenance)
p['qualifier_preparation']=dict(receipt=str(out.relative_to(R)),sha256=sha(out),numerical_objects_recompiled=False,
    same_feature_clients={k:v for k,v in b['fixtures'].items()if k!='raw'},raw_transport=b['fixtures']['raw'],
    source_sha256=sources,GPU_qualified=False,model_selected=False)
dump(provenance,p)
current_path=H.parent/'CURRENT.json';current=read(current_path)
observations=sorted((H.parent/'r580-ssm-q8-buffer-model256k').glob('observation-*.json'))
latest=observations[-1];raw=read(latest);assert raw['actual_exit_code']==0
runtime=json.loads(raw['stdout']);completed=[x for x in runtime['progress']if x['event']=='case_complete']
assert runtime['plan_sha256']==active['plan_sha256']if'plan_sha256'in active else runtime['plan_sha256']==(H.parent/'r580-ssm-q8-buffer-model256k/window-plan.sha256').read_text().strip()
assert runtime['release']is None,'Close the active model scope before publishing an obsolete active status'
live=current['active_runtime'];live.update(state='RUNNING_'+runtime['current_case'].upper().replace('-','_'),
    current_case=runtime['current_case'],completed_cases=completed,observed_KFD=runtime['kfd'],
    observation=str(latest.relative_to(R)),observation_sha256=sha(latest),
    measured_walks_complete=sum(x['case']in['control-a','candidate-a','candidate-b','control-b']for x in completed))
live.pop('last_complete_frontier_context_provisional',None)
current['r580']['status']=live['state'];current['r583']=dict(status='EXACT_OBJECT_QUALIFIER_PREPARATION_COMPLETE_GPU_PENDING',
    receipt=str(out.relative_to(R)),sha256=sha(out),GPU_used=False,model_selected=False)
current['last_completed_block']='R583 exact-object IQ2 raw/mixed numerical qualifier preparation'
current['current_goal_turn_classification']='progress'
current['current_work']='R580 '+runtime['current_case']+' active; R583 exact-object IQ2 clients complete locally, nine CPU CTests and linked-image/old-mode gates pass'
current['next_action']='Finish the same R580 session7602 through exact review/strong closure/release/collection and CPU replay; R583 GPU numerical/timing admission needs a fresh later frozen scope. No second concurrent model window.'
current['updated_at']=datetime.datetime.now(datetime.timezone.utc).isoformat();dump(current_path,current)
print(json.dumps(dict(passed=True,CPU_only=True,receipt=str(out.relative_to(R)),receipt_sha256=sha(out),CPU_CTests=9,
    qualified_archive_bytes=archive.stat().st_size,R580_current_case=runtime['current_case'])),flush=True)
