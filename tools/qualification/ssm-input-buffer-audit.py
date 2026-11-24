# SPDX-License-Identifier: MIT
"""Full native-image preservation and used/reserved resource audit; no GPU."""
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import yaml

R=Path(__file__).resolve().parents[2]
H=R/'evidence/q2-ar-prefill-recovery-20261019/r614-ssm-input-buffer-preparation'
assert all(os.environ.get(k)=='-1' for k in
           ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent,count_function

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def metadata(p):
    raw=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','--notes',str(p)],text=True)
    raw=raw[raw.index('amdhsa.kernels:'):].split('\n...')[0]
    return {r['.name']:r for r in yaml.safe_load(raw)['amdhsa.kernels']}

def object_symbol_bytes(p,want):
    raw=p.read_bytes();shoff=struct.unpack_from('<Q',raw,40)[0]
    ents,n=struct.unpack_from('<HH',raw,58)
    sections=[struct.unpack_from('<IIQQQQIIQQ',raw,shoff+i*ents)for i in range(n)]
    hits=[]
    for table in sections:
        if table[1]not in(2,11):continue
        strings=sections[table[6]];names=raw[strings[4]:strings[4]+strings[5]]
        for at in range(table[4],table[4]+table[5],24):
            name,info,_,index,address,size=struct.unpack_from('<IBBHQQ',raw,at)
            if not 0<index<n or names[name:names.find(b'\0',name)].decode()!=want:continue
            assert info&15==1 and size==64
            section=sections[index];start=section[4]+address-section[3]
            assert section[4]<=start and start+size<=section[4]+section[5]
            hits.append(raw[start:start+size])
    assert hits and all(v==hits[0]for v in hits)
    return hits[0]

build=read(H/'build-result.json');assert build['passed']and sha(R/build['object']['path'])==build['object']['sha256']
parent=R/'evidence/q2-ar-prefill-recovery-20261019/r606-selected-sustained-profile/selected-static-images/co01.hsaco'
images=extract_codeobjects(R/build['object']['path'],H/'candidate-images-final');assert len(images)==1
image=images[0];old=metadata(parent);new=metadata(image)
assert len(old)==25 and len(new)==26
for name,meta in old.items():
    assert meta==new[name],('changed native metadata',name)
    assert function_extent(parent,name)[2]==function_extent(image,name)[2],('changed native instructions',name)
symbols=list(new)
demangled=subprocess.check_output(['c++filt'],input='\n'.join(symbols)+'\n',text=True).splitlines()
names=dict(zip(symbols,demangled,strict=True))
def one(text):
    rows=[s for s,n in names.items()if text in n.replace(' ','')]
    assert len(rows)==1,(text,len(rows))
    return rows[0]
roles=dict(parent=one('DenseF16SsmQ8AddressKernel<2,256,128,2,8,1,'),
    candidate=one('DenseF16SsmInputBufferKernel<256,128,2,8,1,'),
    historical_geometry=one('DenseF16GEMMKernel<128,128,2,4,2,1,false,true,'))
resources={}
for role,symbol in roles.items():
    meta=new[symbol];assert meta['.kernarg_segment_size']==160
    assert meta['.args']==new[roles['parent']]['.args']
    assert meta['.wavefront_size']==32 and meta['.max_flat_workgroup_size']==256
    assert meta['.private_segment_fixed_size']==meta['.vgpr_spill_count']==meta['.sgpr_spill_count']==0
    start,size,_=function_extent(image,symbol)
    text=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump','--mcpu=gfx1151',
        '--disassemble-symbols='+symbol,'-d',str(image)],text=True)
    (H/(role+'-ISA-final.txt')).write_text(text)
    counts=count_function(image,symbol,text)
    assert counts['full_function_byte_coverage']
    kd=object_symbol_bytes(image,symbol+'.kd');rsrc1=struct.unpack_from('<I',kd,48)[0]
    reserve=((rsrc1&63)+1)*8
    assert reserve>=meta['.vgpr_count']
    resources[role]=dict(symbol=symbol,metadata=meta,ISA=counts,
        descriptor_hex=kd.hex(),compute_pgm_rsrc1=rsrc1,reserved_VGPR=reserve,
        occupancy_measured=False)
assert resources['parent']['reserved_VGPR']==248
assert resources['parent']['metadata']['.group_segment_fixed_size']==49152
assert resources['candidate']['metadata']['.group_segment_fixed_size']==49152
for role,want in [('parent',64),('candidate',64)]:
    counts=resources[role]['ISA']['instructions']
    assert sum(n for op,n in counts.items()if op.startswith('v_wmma_f32_16x16x16_f16'))==want
    assert counts['s_barrier']==2 and counts.get('buffer_load_b128',0)>0

# The canonical body is not changed. Recreate the private generated include
# and verify the fail-closed two-edit projection, without a second source owner.
import importlib.util
spec=importlib.util.spec_from_file_location('ssm_input_compose',R/'tools/qualification/ssm-input-buffer-compose.py')
composition=importlib.util.module_from_spec(spec);spec.loader.exec_module(composition)
body=R/'kernels/hip/qwen_flash/f16_projection_body.inc'
generated=R/'build/q2-ssm-input-buffer-r614/ssm-input-buffer-body.inc'
regenerated,proof=composition.compose(body.read_bytes())
assert regenerated==generated.read_bytes()
assert proof==read(generated.with_suffix('.composition.json'))
assert sha(body)==read(R/'docs/development/validation/qwen-ssm-operand-intake-2026-10-30.json')['source']['sha256']
preserved=dict(canonical_body_unchanged=True,reverse_projection_exact=True,
    canonical_sha256=sha(body),generated_sha256=sha(generated),composition=proof)
log=(H/'final-CTest.log').read_text();assert '100% tests passed out of 5'in log
tests=[json.loads(line.split(': ',1)[1])for line in log.splitlines()if re.match(r'^[1-5]: \{',line)]
assert len(tests)==5 and tests[0]==tests[2]and tests[1]==tests[3]
assert tests[0]['pre_enqueue_refusals']==6400 and tests[0]['sticky_failure_checks']==256
assert tests[1]['coordinate_loads']==6062080 and tests[1]['exact_original_live_vectors']==5918720 and tests[1]['masked_tail_vectors']==143360 and tests[1]['invalid_coordinates_refused']==440
assert tests[4]['composition_negatives']==3
sources=['kernels/hip/qwen_flash/f16_projection_body.inc',
    'kernels/hip/qwen_flash/ssm_q8_address_kernel.inc','kernels/hip/qwen_flash/ssm_q8_buffer.hpp',
    'tools/qualification/ssm-input-buffer-probe.hip','tools/qualification/ssm-input-buffer-probe.h',
    'tools/qualification/ssm-input-buffer-entry.inc','tools/qualification/ssm-input-buffer-offset.h',
    'tools/qualification/ssm-input-buffer-load.hpp','tools/qualification/ssm-input-buffer-compose.py',
    'tools/qualification/test-ssm-input-buffer-compose.py','tools/qualification/test-ssm-input-buffer-entry.cpp',
    'tools/qualification/test-ssm-input-buffer-layout.cpp','tools/qualification/ssm_input_buffer/CMakeLists.txt',
    'tools/qualification/ssm-input-buffer-audit.py','tools/qualification/test-ssm-input-buffer-guards.py',
    'include/lie/qwen_ssm_q8_address.h']
record=dict(passed=True,GPU_used=False,numerical_GPU_qualified=False,performance_assessed=False,
    exact_native_functions=25,exact_native_metadata=True,full_native_argument_bytes=160,
    weight_payload_changes=False,arithmetic_contract='Original Q8_0 scales/codes,existing F16 reconstruction,ordered K16 WMMA/F32 accumulation,fused convolution/history/tail',
    resources=resources,legacy_preprocessor_paths=preserved,CPU_tests=tests[:2],ASan_UBSan_LSan=True,
    object=build['object'],parent_image=dict(path=str(parent.relative_to(R)),sha256=sha(parent)),
    candidate_image=dict(path=str(image.relative_to(R)),sha256=sha(image)),
    source_sha256={p:sha(R/p)for p in sources},normal_default_changed=False,
    per2048chunk_bytes=dict(original_Q8_storage=44564480,original_F16_input=10485760,
        weight_instruction_payload_both=713031680,activation_instruction_payload_both=671088640,
        additional_global_memory=0,physical_DRAM_traffic_measured=False),
    hypothesis='Only address delivery of original F16 activation vectors changes:flat64bit pointers to typed buffer32bit offsets. Selected A buffer-mode2,all values,tiling,prefetch order,WMMA/F32 math,convolution/history/tails remain.',
    selected='R584',MTP_paused=True,model_caller_integrated=False,
    new_precision_narrowing=False,original_Q8_bytes_preserved=True,original_F16_input_bits_preserved_by_source=True,
    GPU_input_coherence_and_graph_replay_unqualified=True,
    next='After the existing R612 scope closes,link this immutable object to the full SSM numerical qualifier. Prove actual input refresh across graph replays,full arrays/FP64/tails/history/loaded image and complete operator timing before any model/caller/default claim.',
    future_grant=False)
(H/'ISA-audit-final.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,exact_native_functions=25,
    resources={r:dict(used_VGPR=v['metadata']['.vgpr_count'],reserved_VGPR=v['reserved_VGPR'],
        LDS=v['metadata']['.group_segment_fixed_size'],scratch=v['metadata']['.private_segment_fixed_size'],
        static_packets=v['ISA']['instruction_packets'])for r,v in resources.items()})))
