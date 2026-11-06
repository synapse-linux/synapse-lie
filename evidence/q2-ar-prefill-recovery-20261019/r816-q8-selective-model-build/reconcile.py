# SPDX-License-Identifier: MIT
"""Publish actual paired host-link gates, keeping model/GPU claims open."""
import copy,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    plan=read(H/'masked-build-plan.json');v=read(H/'verification.json');x=read(H/'external-check.json')
    root=H/plan['label'];strong=read(root/'strong-closure.json');release=read(root/'release.json')
    receipt_path=root/'workspace/build/build-receipt.json';receipt=read(receipt_path)
    assert v['passed'] and v['external_passed'] and x['passed'] and strong['passed'] and release['passed']
    assert sha(H/'masked-build-plan.json')==strong['plan_sha256']==release['plan_sha256']==sha(root/'plan.json')
    assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
    assert sha(root/'release.json')==v['release_sha256']==x['release_sha256']
    assert len(strong['artifact_hashes'])==v['artifact_hashes_verified']==7644
    assert read(H/'actual-masked-build-driver-result.json')['actual_child_exit_code']==0
    assert read(H/'external-check-exit.json')['actual_exit_code']==0
    assert len(x['scans'])==2 and all(not s['owned_pids'] and not s['kfd'] and
        not any(s['groups'].values())for s in x['scans'])
    assert x['boot_matches'] and x['model_metadata_unchanged'] and x['receipts_match']
    assert receipt['passed'] and receipt['actual_CTests']==10 and receipt['numerical_GPU_compilations']==0
    review=read(root/'independent-review.json');assert review['passed'] and review['actual_CTests']==10
    assert review['private_flag_and_shared_C17_link_verified']
    binaries={}
    for arm,rows in receipt['binaries'].items():
        binaries[arm]={}
        for role,row in rows.items():
            p=root/'workspace'/row['path'];assert sha(p)==row['sha256']
            assert row['images']['images']==40 and row['images']['expected_native_and_candidate_exact']
            binaries[arm][role]=dict(row,path=str(p.relative_to(R)))
    observations=[]
    for p in root.glob('*.observations.json'):observations+=read(p)
    peaks={key:max(o['sensors'][key] for o in observations if key in o['sensors'])
        for key in ('k10temp/temp1_input','amdgpu/temp1_input')}
    assert peaks['k10temp/temp1_input']<=100000
    result=dict(schema='lie.q8-selective-model-build-qualification.v1',passed=True,label=plan['label'],
        plan_sha256=sha(H/'masked-build-plan.json'),build_receipt_sha256=sha(receipt_path),
        strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],
        artifact_hashes_verified=7644,external_retirement_passed=True,thermal_peaks_mc=peaks,
        actual_CTests=10,shared_C17_compilations=4,host_HIP_compilations=1,
        full_executor_and_adapter_compilations=4,numerical_GPU_compilations=0,
        selected_parent_contract_inverse_exact=True,untouched_archive_members_exact=True,
        six_linked_clients_with_40_exact_images_each=True,binaries=binaries,
        actual_key_address_and_status_resource_refusals_passed=True,
        source_and_host_integration_verified=True,actual_model_route_verified=False,
        GPU_used=False,model_inference=False,model_performance_measured=False,
        normal_artifact_promoted=False,selected_normal='R757',MTP_optimization='paused',future_grant=False)
    (H/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    state=read(E/'CURRENT.json');state['previous_latest_release_before_R816']=copy.deepcopy(state['latest_release'])
    runtime=dict(label=plan['label'],state='CLOSED_MASKED_PAIRED_MODEL_LINK_CTEST_AND_FULL_IMAGES_PASSED',
        plan_sha256=result['plan_sha256'],strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
        released_at=release['released_at'],artifact_hashes_verified=7644,external_retirement_passed=True,
        actual_GPU_qualification=False,model_inference=False,model_performance_measured=False,
        normal_artifact_promoted=False,future_grant=False,keeper=None,server=None,active_commands=[],
        owned_GPU_work_remaining=False,evidence=str((H/'analysis.json').relative_to(R)))
    for name in ('latest_release','latest_remote_window','latest_window','active_runtime',
                 'active_gpu_window','latest_actual_release','runtime','active_window'):state[name]=runtime
    state['latest_build_qualification']=dict(runtime,analysis_sha256=sha(H/'analysis.json'),
        numerical_GPU_compilations=0,actual_CTests=10)
    state['q8_selective_model_build_r816']=result
    state['selective_Q8_followup_after_R806'].update(state='SHARED_C17_MODEL_LINK_AND_IMAGES_QUALIFIED_ACTUAL_MODEL_GATE_PENDING',
        actual_model_link_verified=True,model_launch_verified=False,
        latest_source_evidence=str((H/'analysis.json').relative_to(R)))
    state['owned_gpu_work_remaining']=False
    state['latest_completed_block']='R816 paired shared-C17 model clients actually compiled/linked;10 CTests/full selected+CU images/7644hashes/external retirement pass. Model routes and PP/TG still unmeasured.'
    state['next']=state['next_action']=('One fresh matched shared-core C1 AR model qualification for the R816 pair: '
        'diagnostic eager/capture route and loaded-image witnesses,then warmup/ABBA '
        'PP2048/chunk2048/TG128 on the retained corpus/context sweep. Preserve exact '
        'inputs/cache/session policy and every sample. R757 remains selected;MTP optimization paused.')
    assert not state['goal_achieved']
    (E/'CURRENT.json').write_text(json.dumps(state,indent=2)+'\n')
    final=dict(passed=True,analysis_sha256=sha(H/'analysis.json'),latest_release=runtime,
        latest_operator_scope_retained='R814',goal_achieved=False,new_model_performance=False)
    (H/'final-checks.json').write_text(json.dumps(final,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='binaries'}))


if __name__=='__main__':main()
