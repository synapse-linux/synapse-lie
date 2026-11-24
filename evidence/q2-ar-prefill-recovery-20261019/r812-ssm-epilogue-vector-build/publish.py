# SPDX-License-Identifier: MIT
"""Record actual masked HIP/static results; never label these GPU timings."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    p=read(H/'masked-build-plan.json');v=read(H/'verification.json');root=H/p['label'];W=root/'workspace'
    assert v['passed']and v['external_passed']and v['artifact_hashes_verified']==734
    strong=read(root/'strong-closure.json');release=read(root/'release.json');external=read(H/'external-check.json')
    assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
    assert sha(root/'release.json')==v['release_sha256']==external['release_sha256']
    for n,s in strong['artifact_hashes'].items():assert sha(root/n)==s,n
    assert len(external['scans'])==2 and all(not x['owned_pids']and not x['kfd']and not any(x['groups'].values())for x in external['scans'])
    receipt=read(W/'build/build-receipt.json');review=read(root/'independent-review.json')
    assert review['passed']and review['plan_sha256']==sha(H/'masked-build-plan.json')
    assert review['static_audit']==receipt['static_audit']==read(root/'independent-numerical-images/ISA-audit.json')
    assert receipt['actual_private_HIP_compilations']==2 and receipt['selected_native_compilations']==0 and receipt['actual_CTests']==4
    rows={}
    for role,d in receipt['static_audit']['roles'].items():
        x=d['kernels']['projection'];f=x['full_metadata'];i=x['ISA']
        rows[role]=dict(object_sha256=d['object_sha256'],image_sha256=d['image_sha256'],
            function_sha256=i['code_sha256'],VGPR=f['.vgpr_count'],SGPR=f['.sgpr_count'],
            LDS_bytes=f['.group_segment_fixed_size'],scratch_bytes=f['.private_segment_fixed_size'],
            function_bytes=i['byte_size'],instruction_packets=i['instruction_packets'],
            static_exp=i['instructions'].get('v_exp_f32_e32',0),static_rcp=i['instructions'].get('v_rcp_f32_e32',0),
            static_WMMA=i['instructions'].get('v_wmma_f32_16x16x16_f16',0),
            static_barriers=i['instructions'].get('s_barrier',0))
    assert rows['native']['function_sha256']==rows['sentinel']['function_sha256']
    assert rows['candidate']['function_bytes']==10316 and rows['candidate']['instruction_packets']==1719
    assert all(x['VGPR']==211 and x['LDS_bytes']==49152 and x['scratch_bytes']==0 for x in rows.values())
    peaks={}
    for n in ('build.observations.json','review.observations.json'):
        for sample in read(root/n):
            for k,value in sample['sensors'].items():
                if '/temp'in k and k.endswith('_input')and isinstance(value,int):
                    peaks[k]=max(peaks.get(k,-100000),value)
    assert peaks['k10temp/temp1_input']<=100000
    sources={}
    for name,pin in read(H/'package/workspace-inputs.json').items():
        if name.startswith(('tools/','src/','include/','kernels/','third_party/'))or name=='LICENSE':
            assert sha(R/name)==pin['sha256'],name;sources[name]=pin['sha256']
    next_controls=read(H/'next-qualification-controls-thermal/result.json')
    assert next_controls['child_exit_code']==next_controls['exit_code']==0
    next_sources=['tools/qualification/ssm-epilogue-vector-qualification-compose.py',
        'tools/qualification/test-ssm-epilogue-vector-qualification.py',
        'tools/qualification/ssm_epilogue_vector_component/CMakeLists.txt']
    analysis=dict(schema='lie.ssm-epilogue-vector-masked-build.v1',passed=True,
        plan_sha256=sha(H/'masked-build-plan.json'),actual_HIP_compilations=2,actual_CTests=4,
        selected_native_recompiled=False,sentinel_linked=False,qualifier_client_linked=False,
        extraction_sentinel_function_descriptor_and_metadata_exact=True,
        candidate_full_ABI_and_numerical_controls_exact=True,unchanged_boundary_function=True,
        actual_static_resources=rows,remote_sampled_temperature_mc=peaks,
        source_sha256=sources,next_qualification_source_sha256={n:sha(R/n)for n in next_sources},
        unchanged_next_full_array_timing_graph_oracles=True,actual_next_checker_test_methods=4,
        artifact_hashes_verified=v['artifact_hashes_verified'],strong_sha256=v['strong_sha256'],
        release_sha256=v['release_sha256'],external_retirement_passed=True,
        lease_policy='owner-waived-five-fds',leases=[],ports=[],
        GPU_used=False,model_inference=False,numerical_GPU_qualified=False,
        performance_measured=False,normal_default_changed=False,future_grant=False,
        static_code_reduction_is_not_dynamic_math_reduction=True,
        next='Reuse exact R812 candidate object; link the unchanged complete SSM GPU qualifier to exact selected native archives; then fresh full arrays/FP64/graph/loaded-image and timing scope before normal integration')
    (H/'analysis.json').write_text(json.dumps(analysis,indent=2)+'\n')
    current=E/'CURRENT.json';state=read(current)
    runtime=dict(label=p['label'],state='CLOSED_MASKED_HIP_SENTINEL_CANDIDATE_4_CTEST_STATIC_AUDIT_PASSED_GPU_UNEXECUTED',
        plan_sha256=analysis['plan_sha256'],strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
        released_at=release['released_at'],artifact_hashes_verified=v['artifact_hashes_verified'],
        external_retirement_passed=True,actual_GPU_qualification=False,model_inference=False,
        model_performance_measured=False,normal_artifact_promoted=False,future_grant=False,
        keeper=None,server=None,active_commands=[],owned_GPU_work_remaining=False,
        evidence=str((H/'analysis.json').relative_to(R)))
    for k in ('latest_release','latest_remote_window','latest_window','active_runtime','active_gpu_window',
              'latest_actual_release','runtime','active_window','latest_build_qualification'):state[k]=runtime
    state['ssm_epilogue_vector_r811'].update(state='HIP_SENTINEL_CANDIDATE_4_CTEST_PASSED_CLIENT_AND_GPU_UNEXECUTED',
        actual_build_evidence=str((H/'analysis.json').relative_to(R)),latest_actual_release_remains='R812')
    state['ssm_epilogue_vector_r812']=dict(passed=True,
        evidence=str((H/'analysis.json').relative_to(R)),analysis_sha256=sha(H/'analysis.json'),
        actual_HIP_compilations=2,actual_CTests=4,actual_static_resources=rows,
        artifact_hashes_verified=v['artifact_hashes_verified'],
        extraction_sentinel_exact=True,qualifier_client_linked=False,
        numerical_GPU_qualified=False,performance_measured=False,normal_default_changed=False)
    state['next']=analysis['next']+'. R757 remains selected; preserve R806 selective positive Q8 cells; MTP optimization stays paused.'
    state['goal_achieved']=False
    current.write_text(json.dumps(state,indent=2)+'\n')
    print(json.dumps(dict(passed=True,actual_HIP_compilations=2,actual_CTests=4,
        function_bytes_native=19936,function_bytes_candidate=10316,GPU_used=False,performance_measured=False)))


if __name__=='__main__':main()
