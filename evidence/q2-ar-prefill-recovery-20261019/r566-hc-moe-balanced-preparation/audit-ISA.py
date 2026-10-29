# SPDX-License-Identifier: MIT
"""Bind the selected HC producer and all original functions before GPU work."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(p.read_text())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
b=read(H/'build-result.json');assert b['passed'] and not b['GPU_used']
for name,digest in b['source_sha256'].items():assert sha(R/name)==digest,name
assert sha(R/b['candidate']['path'])==b['candidate']['sha256']
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent,count_function
tool=Path('/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py')
spec=importlib.util.spec_from_file_location('isa',tool)
isa=importlib.util.module_from_spec(spec);spec.loader.exec_module(isa)
image=extract_codeobjects(R/b['candidate']['path'],H/'candidate-images2')[0]
parent=R/b['selected_parent_image']['path'];assert sha(parent)==b['selected_parent_image']['sha256']
normal_receipt=H.parent/'r509-hc-moe-normal-delivery-preparation/build-receipt.json'
normal=read(normal_receipt);selected=R/normal['candidate_image_path']
assert sha(selected)==normal['candidate_image_sha256']
reconciled={}
for name,digest in normal['source_sha256'].items():
    if name=='tools/qualification/hc_moe_issue_fence_model/CMakeLists.txt':
        historical=subprocess.check_output(['git','show','46ad5b8cb:'+name],cwd=R)
        assert hashlib.sha256(historical).hexdigest()==digest
        accepted=subprocess.check_output(['git','show','0dda4dbc9:'+name],cwd=R)
        assert accepted==(R/name).read_bytes()
        assert accepted.startswith(historical)
        assert accepted[len(historical):]==b'add_test(NAME hc-issue-fence-normal-delivery-policy COMMAND "${CMAKE_COMMAND}"\n "-DREPOSITORY=${LIE_ROOT}"\n -P "${LIE_ROOT}/tests/qwen_hc_moe_delivery_policy.cmake")\nset_tests_properties(hc-issue-fence-normal-delivery-policy PROPERTIES TIMEOUT 60)\n'
        reconciled[name]=dict(original_sha256=digest,current_sha256=sha(R/name),
            historical_commit='46ad5b8cb',accepted_test_only_commit='0dda4dbc9',
            change='Four appended CMake test lines only;no numerical/model source difference.')
    else:assert sha(R/name)==digest,name
md={m['.name']:m for m in isa.metadata([image])}
pm={m['.name']:m for m in isa.metadata([parent])}
nm={m['.name']:m for m in isa.metadata([selected])}
assert len(md)==13 and len(pm)==12 and set(pm)<set(md)
for name in pm:
    assert md[name]==pm[name]
    assert function_extent(image,name)[1:]==function_extent(parent,name)[1:],name
names={r:next(n for n in md if term in n)for r,term in (
    ('parent','HcMoeHalfIssueFenceKernel'),('candidate','HcMoeBalancedPrepareKernel'))}
assert names['parent']in nm and md[names['parent']]==nm[names['parent']]
assert function_extent(image,names['parent'])[1:]==function_extent(selected,names['parent'])[1:]
resources={}
for role,symbol in names.items():
    asm=subprocess.check_output(['/opt/rocm/lib/llvm/bin/llvm-objdump','-d','--disassemble-symbols='+symbol,str(image)],text=True)
    (H/(role+'-ISA.txt')).write_text(asm)
    machine=count_function(image,symbol,asm);m=md[symbol]
    assert len(m['.args'])==16 and m['.kernarg_segment_size']==112
    assert m['.args']==md[names['parent']]['.args'] and m['.wavefront_size']==32
    assert m['.private_segment_fixed_size']==m.get('.vgpr_spill_count',0)==m.get('.sgpr_spill_count',0)==0
    assert machine['instructions'].get('s_barrier')==4
    assert not machine['instructions'].get('s_sendmsg_rtn_b64',0)
    assert sum(n for op,n in machine['instructions'].items()if op.startswith('global_load_'))>0
    assert sum(n for op,n in machine['instructions'].items()if op.startswith(('v_fma','v_dual_fmac','v_dual_fma')))>0
    resources[role]=dict(symbol=symbol,metadata=m,ISA=machine)
record=dict(passed=True,GPU_used=False,normal_default_changed=False,
    all12_previous_functions_and_complete_metadata_exact=True,selected_R509_producer_body_and_metadata_exact=True,
    selected_R509_source_and_image_verified=True,accepted_host_test_only_source_reconciliation=reconciled,
    parent_image_sha256=sha(parent),
    selected_R509_image_sha256=sha(selected),normal_build_receipt_sha256=sha(normal_receipt),
    image=dict(path=str(image.relative_to(R)),sha256=sha(image)),object=b['candidate'],
    resources=resources,actual_GPU_numerics_qualified=False,performance_measured=False,
    original_four_barriers_and_16_argument_ABI=True,dynamic_occupancy_measured=False,
    bandwidth_measured=False,achieved_bandwidth=None,source_and_build_receipt_sha256=sha(H/'build-result.json'),
    audit_script_sha256=sha(Path(__file__)),ISA_tool_sha256=sha(tool),future_grant=False)
(H/'ISA-proof.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,old_functions_exact=12,selected_R509_body_exact=True,
    resources={r:dict(packets=x['ISA']['instruction_packets'],VGPR=x['metadata']['.vgpr_count'],
        SGPR=x['metadata']['.sgpr_count'],LDS=x['metadata']['.group_segment_fixed_size'],
        scratch=x['metadata']['.private_segment_fixed_size'])for r,x in resources.items()},GPU_used=False)),flush=True)
