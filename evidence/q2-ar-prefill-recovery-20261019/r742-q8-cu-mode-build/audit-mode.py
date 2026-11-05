# SPDX-License-Identifier: MIT
"""Compare all encoded packets allowing the mode-dependent fence/barrier sequence."""
import hashlib
import json
from pathlib import Path
import sys

H=Path(__file__).resolve().parent;ROOT=H.parents[2]
read=lambda p:json.loads(p.read_bytes())
p=read(H/'masked-build-plan.json');w=H/p['label']/'workspace'
sys.path.insert(0,str(ROOT/'tools/qualification'))
from amdgpu_function_isa import _INSTRUCTION,function_extent
r=read(w/'build-receipt.json')['corrected_static_audit']['objects']
packets={};bodies={}
for role in r:
    start,size,body=function_extent(w/'numerical-images'/role/'co00.hsaco',r[role]['target']['symbol'])
    bodies[role]=body
    packets[role]=[(n,int(a,16)-start,words.split())for n,a,words in
        (m.groups()for m in _INSTRUCTION.finditer((w/'numerical-images'/role/'target-ISA.txt').read_text()))
        if start<=int(a,16)<start+size]
assert len(packets['parent'])==len(packets['candidate'])==175
different=[]
for index,(a,b)in enumerate(zip(packets['parent'],packets['candidate'])):
    if (a[0],a[2])!=(b[0],b[2]):different.append(dict(index=index,native=a,candidate=b))
assert [x['index']for x in different]==[106,107]
assert [x['native'][0]for x in different]==['s_barrier','buffer_gl0_inv']
assert [x['candidate'][0]for x in different]==['s_waitcnt_depctr','s_barrier']
assert len(bodies['parent'])==1036 and len(bodies['candidate'])==1032
for role in r:
    md=r[role]['target']['full_metadata']
    assert(md['.vgpr_count'],md['.sgpr_count'],md['.group_segment_fixed_size'])==(36,11,2560)
    assert md['.workgroup_processor_mode']==(1 if role=='parent'else 0)
record=dict(passed=True,GPU_used=False,packets_per_function=175,different_packets=different,
    all_other_opcode_and_encoded_words_identical=True,arithmetic_load_LDS_packets_identical=True,
    byte_sizes={role:len(body)for role,body in bodies.items()},
    function_sha256={role:hashlib.sha256(body).hexdigest()for role,body in bodies.items()},
    native_WGP_mode=1,candidate_CU_mode=0,VGPR=36,SGPR=11,LDS_bytes=2560,
    failed_equal_offset_reader_assumption_retained=True,
    numerical_GPU_or_performance_claim=False)
(H/'single-mode-delta.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,changed_packets=2,all_other_packets_exact=True,GPU_used=False)))
