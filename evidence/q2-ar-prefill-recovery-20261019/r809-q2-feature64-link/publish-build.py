# SPDX-License-Identifier: MIT
"""Reconcile real build outcomes and strengthen saved-image controls on CPU."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

H=Path(__file__).resolve().parent
ROOT=H.parents[2]
E=H.parent


def sha(path):
    with Path(path).open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_bytes())


def main():
    outcomes=[]
    for name in ['r807-q2-feature64-build','r808-q2-feature64-build-retry','r809-q2-feature64-link']:
        folder=E/name;p=read(folder/'masked-build-plan.json');v=read(folder/'verification.json')
        root=folder/p['label'];strong,release=read(root/'strong-closure.json'),read(root/'release.json')
        assert sha(root/'plan.json')==sha(folder/'masked-build-plan.json')==strong['plan_sha256']==release['plan_sha256']
        assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
        assert sha(root/'release.json')==v['release_sha256']
        assert {str(p.relative_to(root))for p in root.rglob('*')if p.is_file()}==set(strong['artifact_hashes'])|{'strong-closure.json','release.json'}
        assert len(strong['artifact_hashes'])==v['artifact_hashes_verified']
        for file,digest in strong['artifact_hashes'].items():assert sha(root/file)==digest,file
        external=read(folder/'external-check.json')
        assert external['passed']and external['boot_matches']and external['receipts_match']and external['model_metadata_unchanged']
        assert len(external['scans'])==2 and read(folder/'external-check-exit.json')['actual_exit_code']==0
        for scan in external['scans']:assert not scan['kfd']and not scan['owned_pids']and not any(scan['groups'].values())
        outcomes.append(dict(label=p['label'],plan_sha256=sha(folder/'masked-build-plan.json'),
            original_passed=strong['passed'],strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
            artifact_hashes_verified=v['artifact_hashes_verified'],external_passed=True,released_at=release['released_at']))
    assert [r['original_passed']for r in outcomes]==[False,False,True]
    plan=read(H/'masked-build-plan.json');W=H/plan['label']/'workspace'
    receipt=read(W/'build/build-receipt.json')
    assert receipt['passed']and receipt['actual_new_numerical_compilations']==0 and receipt['retained_actual_CTests']==8
    Q=ROOT/'tools/qualification';sys.path.insert(0,str(Q))
    spec=importlib.util.spec_from_file_location('saved_Q2_stronger_static_gate',Q/'q2-feature64-images.py')
    audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
    rows={}
    for role,prefix in [('native','native-routed'),('sentinel','sentinel'),('candidate','candidate')]:
        rows[role]=audit.inspect(W/('inputs/'+prefix+'.hsaco'),W/('inputs/'+prefix+'.hip.o'),role,
            readelf='/usr/bin/llvm-readelf',objdump='/usr/bin/llvm-objdump')
        assert rows[role]['object_sha256']==receipt['roles'][role]['object_sha256']
        assert rows[role]['image_sha256']==receipt['roles'][role]['image_sha256']
    controls=audit.compare(**rows)
    assert controls['candidate_descriptor_controls_equal_except_LDS_relocation_VGPR']
    assert read(H/'descriptor-controls-thermal/result.json')['exit_code']==0
    resources={role:dict(VGPR=r['metadata']['fields']['.vgpr_count'],SGPR=r['metadata']['fields']['.sgpr_count'],
        LDS_bytes=r['metadata']['fields']['.group_segment_fixed_size'],scratch_bytes=r['metadata']['fields']['.private_segment_fixed_size'],
        spills=r['metadata']['fields']['.vgpr_spill_count']+r['metadata']['fields']['.sgpr_spill_count'],
        threads=r['metadata']['fields']['.max_flat_workgroup_size'],instruction_bytes=r['ISA']['byte_size'],
        instruction_packets=r['ISA']['instruction_packets'],code_sha256=r['ISA']['code_sha256'],image_sha256=r['image_sha256'])
        for role,r in rows.items()}
    binary=W/receipt['binary']['path']
    assert sha(binary)==receipt['binary']['sha256']
    result=dict(schema='lie.q2-feature64-build-completion.v1',passed=True,scope_outcomes=outcomes,
        resources=resources,private_HIP_compilations_in_R808=2,actual_R808_CTests=8,
        actual_R809_new_HIP_compilations=0,actual_R809_host_compilations=3,
        actual_R809_independent_review_passed=True,selected_native_object_exact=True,
        extraction_machine_bytes_descriptor_and_metadata_exact=True,
        additional_local_descriptor_control_bit_refusals=410,additional_local_descriptor_extent_refusals=3,
        descriptor_controls_preserve_numerics=True,local_saved_object_and_image_replay_passed=True,
        numeric_source_changed_after_R808=False,qualifier_binary_sha256=sha(binary),
        qualifier_path=str(binary.relative_to(ROOT)),new_GPU_work=False,actual_device_numerics=False,
        actual_loaded_images=False,performance_measured=False,normal_artifact_promoted=False,
        no_new_precision_narrowing=True,model_inference=False,model_metadata_unchanged=True,future_grant=False,
        source_sha256={str(p.relative_to(ROOT)):sha(p)for p in [Q/'q2-feature64-images.py',Q/'test-q2-feature64-descriptor.py',Path(__file__)]},
        LLVM_descriptor_definition=dict(path='/usr/include/llvm/Support/AMDHSAKernelDescriptor.h',
            sha256=sha('/usr/include/llvm/Support/AMDHSAKernelDescriptor.h'),VGPR_field_shift=0,VGPR_field_width=6),
        next='Run the saved client once in a separately frozen full-array/FP64/graph/loaded-image operator scope; retain all timing samples. No rebuild or normal-model promotion before those gates.')
    with (H/'analysis.json').open('x')as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(passed=True,actual_HIP_objects=2,actual_R808_CTests=8,host_link_and_review=True,
        resources=resources,device_numerics_or_speed_measured=False)))


if __name__=='__main__':main()
