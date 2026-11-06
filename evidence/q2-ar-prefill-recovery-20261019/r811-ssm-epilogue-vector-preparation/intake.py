# SPDX-License-Identifier: MIT
"""Audit the selected archive, full native SSM image and a single source edit."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys

H=Path(__file__).resolve().parent
R=H.parents[2]
E=H.parent
Q=R/'tools/qualification'
sys.path.insert(0,str(Q))
from hip_codeobjects import codeobject_spans
from amdgpu_function_isa import count_function,kernel_descriptor

sha=lambda raw:hashlib.sha256(raw).hexdigest()
read=lambda p:json.loads(p.read_bytes())


def main():
    assert all(os.environ.get(k)=='-1' for k in
               ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
    selected=E/'r757-q8-cu-normal-build-r6/lie-q8-cu-normal-build-20261105-r757/workspace'
    receipt=read(selected/'build-receipt.json')
    archive=selected/receipt['archives']['model']['path']
    assert sha(archive.read_bytes())==receipt['archives']['model']['sha256']
    members=subprocess.check_output(['ar','t',str(archive)],text=True).splitlines()
    member='f16_projection.hip.o'
    assert members.count(member)==1
    obj=subprocess.check_output(['ar','p',str(archive),member])
    prior=E/'r772-ssm-stage32-build-r2/lie-ssm-stage32-build-20261106-r772'
    contract=read(prior/'workspace/input-contract.json')
    assert sha(obj)==contract['native_object_sha256']
    spans=codeobject_spans(obj);assert len(spans)==1
    start,length=spans[0];image=obj[start:start+length]
    assert sha(image)==contract['native_image_sha256']
    historical=prior/'independent-numerical-images/native-images/co00.hsaco'
    assert image==historical.read_bytes()
    path=H/'native-image.hsaco';path.write_bytes(image)
    old=read(prior/'independent-numerical-images/ISA-audit.json')
    assert old['image_sha256']['native']==sha(image)
    resources={}
    for role,symbol in contract['native_symbols'].items():
        text=subprocess.check_output(['/usr/bin/llvm-objdump','--mcpu=gfx1151',
              '--disassemble-symbols='+symbol,'-d',str(path)],text=True,timeout=30)
        (H/(role+'-ISA.txt')).write_text(text)
        counted=count_function(path,symbol,text)
        assert counted['code_sha256']==contract['native_function_sha256'][role]
        retained=old['objects']['native'][role]
        for key in ['byte_size','code_sha256','instruction_packets','instructions']:
            assert counted[key]==retained['ISA'][key],key
        _,descriptor=kernel_descriptor(path,symbol)
        resources[role]=dict(full_metadata=retained['full_metadata'],ISA=counted,
            descriptor_hex=descriptor.hex(),
            metadata_provenance='Retained validated full metadata for byte-identical image; no YAML reparse')
    normal_body=selected/'build/runtime/lie-ssm-grid4/ssm-grid4-fixed-body.inc'
    s=importlib.util.spec_from_file_location('compose',Q/'ssm-epilogue-vector-compose.py')
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
    original_body=(R/'kernels/hip/qwen_flash/f16_projection_body.inc').read_bytes()
    fixed,_=m.isolation.grid.compose(original_body)
    assert normal_body.read_bytes()==fixed
    # Validate all current canonical source dependencies recorded by the prior
    # selected-body audit. No upstream sibling tree or model payload is read.
    dependencies={}; compatibility=[]
    for name,digest in contract['input_sha256'].items():
        if name.startswith(('kernels/hip/qwen_flash/','include/lie/','src/models/')):
            p=R/name
            raw_dependency=p.read_bytes()
            if sha(raw_dependency)!=digest:
                # R757 adds one terminal dense-Q8 route enumeration. It changes
                # no existing enumerator, struct, SSM ABI, helper or statement.
                # Validate the exact addition instead of ignoring header drift.
                assert name=='include/lie/qwen_matrix.h',name
                before=b'    LIE_QWEN_DENSE_Q8_K_COOPERATIVE\n'
                after=b'    LIE_QWEN_DENSE_Q8_K_COOPERATIVE,\n    LIE_QWEN_DENSE_Q8_K_CU_MODE\n'
                old_dependency=(prior/'workspace'/name).read_bytes()
                assert sha(old_dependency)==digest
                assert old_dependency.count(before)==raw_dependency.count(after)==1
                assert old_dependency.replace(before,after,1)==raw_dependency
                compatibility.append(dict(path=name,old_sha256=digest,
                    current_sha256=sha(raw_dependency),
                    exact_change='Append terminal dense-Q8 CU route; all pre-existing declarations exact'))
            dependencies[name]=sha(raw_dependency)
    preprocessed=R/'build/ssm-b-lookahead-r692/selected-parent-preprocessed.ii'
    expansion=preprocessed.read_bytes()
    source_binding=read(E/'r691-current-ssm-readiness-intake/intake.json')['source_binding']
    assert sha(expansion)==source_binding['preprocessed_source_sha256']
    assert source_binding['active_full_token_tile'] is False
    assert source_binding['active_Q8_buffer_mode']==2
    # The selected executable, not an unlinked sibling, contains this complete
    # image. Read executable sections only; this is not a model payload hash.
    binary=selected/'build/model/synapse-lie-bench-captured'
    raw=binary.read_bytes()
    assert sha(raw)=='be8402bb348ce016494a765a4c3269476310a727d9c663e1fe8a3e68eb4e6896'
    # Scan the actual HIP section, not host debug/string data which can contain
    # unrelated ELF magic. Neither input executable nor its evidence is edited.
    fatbin=H/'selected-fatbin.bin'
    subprocess.run(['objcopy','-O','binary','--only-section=.hip_fatbin',
                    str(binary),str(fatbin)],check=True,timeout=30)
    device=fatbin.read_bytes()
    matching=[(a,b)for a,b in codeobject_spans(device) if device[a:a+b]==image]
    assert len(matching)==1
    profile=read(E/'r802-current-selected-prefill-reconciliation/analysis.json')
    assert profile['current_numeric_control']=='R757' and profile['unknown_duration_ns']==0
    leaf=next(x for x in profile['kernels'] if 'DenseF16SsmGrid4FixedKernel<' in x['name'])
    assert leaf['calls']==4608
    candidate,proof=m.compose(*m.isolation.inputs())
    sentinel,_=m.compose(*m.isolation.inputs(),sentinel=True)
    key='ssm-epilogue-vector-body.inc'
    assert {k for k in candidate if candidate[k]!=sentinel[k]}=={key}
    result=dict(schema='lie.ssm-epilogue-vector-current-intake.v1',passed=True,
        source_sha256=sha(Path(__file__).read_bytes()),
        selected='R757',current_profile='R802 replays R785 selected-control trace',
        measured_leaf=leaf,whole_prefill_share_percent=leaf['kernel_ns']/profile['totals_ns']['kernel_ns']*100,
        native_archive_sha256=sha(archive.read_bytes()),native_member=member,
        native_object_sha256=sha(obj),native_image_sha256=sha(image),
        complete_image_in_selected_executable=True,full_function_byte_audit=resources,
        source_binding=source_binding,canonical_dependencies_sha256=dependencies,
        dependency_compatibility=compatibility,
        complete_canonical_grid_body_exact=True,source_composition=proof,
        shape=dict(M=16384,K=2560,N=2048,channels=10240,taps=4),
        storage=dict(weights='Original Q8_0, 34 bytes per K32 block',input='F16',
                     accumulation='Original ordered F32 WMMA',convolution='Original F32 four-tap and SiLU'),
        priced_bytes=dict(weight_footprint=16384*2560//32*34,
            logical_weight_requests=16384*2560//32*34*16,
            input_footprint=2048*2560*2,logical_input_requests=2048*2560*2*64),
        hypothesis=dict(axis='Code size of fully unrolled convolution vector epilogue',
            change='Keep v=0..3 as a bounded loop, leaving accumulator-index loops and matrix body exact',
            potential_benefit='Reduce repeated static exp/rcp and epilogue instruction footprint; not measured',
            potential_cost='Add loop/control/index work for four independent output vectors',
            no_claim_of_reduced_dynamic_math_or_physical_bandwidth=True),
        prior_unchanged_negatives=['R693 LDS B lookahead','R750 CU mode','R773 K32 stage',
                                  'R512 full-token specialization','R612 tap cache'],
        GPU_used=False,HIP_compiled=False,numerical_GPU_qualified=False,
        performance_measured=False,normal_default_changed=False,future_grant=False,
        next='Compile exact extraction sentinel and candidate GPU-masked; refuse sentinel code mismatch, spill or changed math controls before complete GPU arrays/timing')
    (H/'intake.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=True,selected_image_exact=True,
        whole_prefill_share_percent=result['whole_prefill_share_percent'],
        GPU_used=False,HIP_compiled=False)))


if __name__=='__main__':main()
