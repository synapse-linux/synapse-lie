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
H=R/'evidence/q2-ar-prefill-recovery-20261019/r609-ssm-q8-tap-cache-preparation'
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
images=extract_codeobjects(R/build['object']['path'],H/'candidate-images');assert len(images)==1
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
    candidate=one('DenseF16SsmTapCacheKernel<256,128,2,8,1,'),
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
    (H/(role+'-ISA.txt')).write_text(text)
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

# The normal and historical preprocessor paths must remain exactly identical.
before=read(H/'f16_projection_body.inc.before.raw.json')
raw=base64.b64decode(before['data']);assert hashlib.sha256(raw).hexdigest()==before['sha256']
oldbody=H/'body-before.inc';oldbody.write_bytes(raw)
body=R/'kernels/hip/qwen_flash/f16_projection_body.inc'
tokens=re.compile(r'"(?:\\.|[^"\\])*"|[A-Za-z_][A-Za-z_0-9]*|[^\s]')
modes=dict(native=[],buffer=['LIE_SSM_PRIVATE_NUMERICAL_QUALIFIER=1','LIE_QWEN_SSM_Q8_ADDRESS_QUALIFIER=1'],
    planar=['LIE_QWEN_SSM_PLANAR=1'],small=['LIE_QWEN_SSM_SMALL_TILE=1'],
    scale=['LIE_QWEN_SSM_REGISTER_SCALE_A=1'],register_b=['LIE_QWEN_SSM_REGISTER_B=1'],
    output=['LIE_OUTPUT_Q8_PRIVATE_QUALIFICATION=1','LIE_QWEN_OUTPUT_Q8_ADDRESS_QUALIFIER=1'])
preserved={}
for name,defs in modes.items():
    output=[]
    for path in(oldbody,body):
        argv=['/opt/rocm/llvm/bin/clang++','-E','-P','-x','c++']+['-D'+d for d in defs]+[str(path)]
        p=subprocess.run(argv,capture_output=True,timeout=20);assert p.returncode==0,(name,p.stderr)
        output.append(tokens.findall(p.stdout.decode()))
    assert output[0]==output[1],name
    preserved[name]=hashlib.sha256(json.dumps(output[0]).encode()).hexdigest()
log=(H/'CTest.log').read_text();assert '100% tests passed out of 4'in log
tests=[json.loads(line.split(': ',1)[1])for line in log.splitlines()if re.match(r'^[1-4]: \{',line)]
assert len(tests)==4 and tests[0]==tests[2]and tests[1]==tests[3]
assert tests[0]['pre_enqueue_refusals']==6400 and tests[0]['sticky_failure_checks']==256
assert tests[1]['coefficient_producers']==524288 and tests[1]['native_coordinate_consumers']==67108864 and tests[1]['corrupted_or_swapped_taps_refused']==832
sources=['kernels/hip/qwen_flash/f16_projection_body.inc',
    'kernels/hip/qwen_flash/ssm_q8_address_kernel.inc','kernels/hip/qwen_flash/ssm_q8_buffer.hpp',
    'tools/qualification/ssm-q8-tap-cache-probe.hip','tools/qualification/ssm-q8-tap-cache-probe.h',
    'tools/qualification/ssm-q8-tap-cache-entry.inc','tools/qualification/test-ssm-q8-tap-cache-entry.cpp',
    'tools/qualification/test-ssm-q8-tap-cache-layout.cpp','tools/qualification/ssm_q8_tap_cache/CMakeLists.txt',
    'include/lie/qwen_ssm_q8_address.h']
record=dict(passed=True,GPU_used=False,numerical_GPU_qualified=False,performance_assessed=False,
    exact_native_functions=25,exact_native_metadata=True,full_native_argument_bytes=160,
    weight_payload_changes=False,arithmetic_contract='Original Q8_0 scales/codes,existing F16 reconstruction,ordered K16 WMMA/F32 accumulation,fused convolution/history/tail',
    resources=resources,legacy_preprocessor_paths=preserved,CPU_tests=tests[:2],ASan_UBSan_LSan=True,
    object=build['object'],parent_image=dict(path=str(parent.relative_to(R)),sha256=sha(parent)),
    candidate_image=dict(path=str(image.relative_to(R)),sha256=sha(image)),
    source_sha256={p:sha(R/p)for p in sources},normal_default_changed=False,
    per2048chunk_bytes=dict(original_Q8_storage=16384*80*34,weight_instruction_payload_both=16384*80*34*16,
        activation_instruction_payload_both=2048*2560*2*64,
        parent_convolution_coefficient_lane_payload=640*256*16*128,
        candidate_convolution_coefficient_lane_payload=640*256*16,
        extra_wave_private_LDS_bytes=4096,extra_LDS_allocation_bytes=0,
        physical_DRAM_traffic_measured=False),
    historical=dict(old_sliding_body='r65-ssm-sliding-epilogue:onefeature/lane and sliding values;not repeated here',
        current_control='R584 buffer-mode2 and original float4 stores',
        changed_factor='Only coefficient delivery to the original vectorized convolution;unchanged tile,matrix,activation reuse,output stores and FP32 arithmetic'),
    next='Link exact numerical object to the original full SSM qualifier;also refresh coefficient inputs between graph replays. No arithmetic/default/speed claim before actual GPU arrays/timing.',
    future_grant=False)
(H/'ISA-audit.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,exact_native_functions=25,
    resources={r:dict(used_VGPR=v['metadata']['.vgpr_count'],reserved_VGPR=v['reserved_VGPR'],
        LDS=v['metadata']['.group_segment_fixed_size'],scratch=v['metadata']['.private_segment_fixed_size'],
        static_packets=v['ISA']['instruction_packets'])for r,v in resources.items()})))
