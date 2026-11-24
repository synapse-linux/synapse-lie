# SPDX-License-Identifier: MIT
"""Inspect full SSM code objects and the actual C17/host tests; no GPU calls."""
import ast
import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

R=Path(__file__).resolve().parents[2]
H=R/'evidence/q2-ar-prefill-recovery-20261019/r576-ssm-q8-native-address-preparation'
B=R/'build/q2-ssm-q8-native-address-r576'
assert all(os.environ.get(k)=='-1' for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))

def sha(path):
  with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()

before=json.loads((H/'original-body.raw.json').read_bytes())
original=base64.b64decode(before['data'])
assert hashlib.sha256(original).hexdigest()==before['sha256']
old=H/'original-body.inc';old.write_bytes(original)
body=R/'kernels/hip/qwen_flash/f16_projection_body.inc'
token=re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|[A-Za-z_][A-Za-z_0-9]*|(?:\d+\.?\d*|\.\d+)(?:[EePp][+-]?\d+)?[A-Za-z_0-9]*|[^\s]')
modes=dict(native=[],planar=['LIE_QWEN_SSM_PLANAR=1'],panel8=['LIE_QWEN_SSM_PLANAR=2'],
    full_token=['LIE_QWEN_SSM_FULL_TOKENS=1'],compact=['LIE_QWEN_SSM_COMPACT_A=1'],
    register_scale=['LIE_QWEN_SSM_REGISTER_SCALE_A=1'],register_a=['LIE_QWEN_SSM_REGISTER_A=1'],
    register_b=['LIE_QWEN_SSM_REGISTER_B=1'],striped=['LIE_QWEN_SSM_STRIPED_B=1'],
    row_serial=['LIE_QWEN_SSM_A_ROW_SERIAL=1'],k16_fragment=['LIE_QWEN_SSM_K16_FRAGMENT_SERIAL=1'],
    input_late=['LIE_QWEN_SSM_INPUT_LATE=1'],token_reuse=['LIE_QWEN_SSM_TOKEN_REUSE=1'],
    feature_reuse=['LIE_QWEN_SSM_FEATURE_REUSE=1'],wave16=['LIE_QWEN_SSM_WAVE16=1'],
    b_pingpong=['LIE_SSM_PRIVATE_NUMERICAL_QUALIFIER=1','LIE_QWEN_SSM_B_PINGPONG=1'],
    prefetch_fence=['LIE_SSM_PRIVATE_NUMERICAL_QUALIFIER=1','LIE_QWEN_SSM_PREFETCH_FENCE_QUALIFIER=1'])
cc=['/opt/rocm/llvm/bin/clang++','-E','-P','-x','c++']
contracts={}
for name,defines in modes.items():
  outputs=[]
  for path in (old,body):
    call=subprocess.run(cc+['-D'+d for d in defines]+[str(path)],capture_output=True,timeout=20)
    assert call.returncode==0,(name,call.stderr)
    outputs.append(token.findall(call.stdout.decode()))
  assert outputs[0]==outputs[1],name
  contracts[name]=hashlib.sha256(json.dumps(outputs[0]).encode()).hexdigest()
refused={}
for flag in ['not-private','LIE_QWEN_SSM_B_PINGPONG','LIE_QWEN_SSM_STRIPED_B',
    'LIE_QWEN_SSM_INPUT_LATE','LIE_QWEN_SSM_A_ROW_SERIAL','LIE_QWEN_SSM_K16_FRAGMENT_SERIAL',
    'LIE_QWEN_SSM_PREFETCH_FENCE_QUALIFIER','LIE_QWEN_SSM_STAGE_MARK']:
  defs=['LIE_QWEN_SSM_Q8_ADDRESS_QUALIFIER=1']
  if flag!='not-private':defs+=['LIE_SSM_PRIVATE_NUMERICAL_QUALIFIER=1',flag+'=1']
  call=subprocess.run(cc+['-D'+d for d in defs]+[str(body)],capture_output=True,timeout=20)
  assert call.returncode and b'error:' in call.stderr,flag
  (H/('refused-'+flag+'.stderr')).write_bytes(call.stderr)
  refused[flag]=call.returncode

sys.path.insert(0,str(R/'tools/qualification'))
from hip_codeobjects import extract_codeobjects
from amdgpu_function_isa import function_extent,count_function
spec=importlib.util.spec_from_file_location('ssm_address_isa','/home/paperboy/.codex/skills/kernel-specialization/scripts/isa_audit.py')
isa=importlib.util.module_from_spec(spec);spec.loader.exec_module(isa)
selected=H/'selected-f16_projection.hip.o'
selected.write_bytes(subprocess.check_output(['ar','p',str(R/'build/q2-hc-moe-balanced-model-r568/libgufo_qwen38_flash_next.a'),'f16_projection.hip.o']))
objects=dict(selected=selected,original=next(B.glob('CMakeFiles/ssm_q8_address_original.dir/**/*.hip.o')),
    candidate=next(B.glob('CMakeFiles/ssm_q8_address_candidate.dir/**/*.hip.o')))
images={}
for role,obj in objects.items():
  rows=extract_codeobjects(obj,H/(role+'-images'));assert len(rows)==1
  images[role]=rows[0]
metadata={role:{m['.name']:m for m in isa.metadata([p])} for role,p in images.items()}
assert len(metadata['selected'])==len(metadata['original'])==24 and len(metadata['candidate'])==27
for name,meta in metadata['selected'].items():
  _,size,data=function_extent(images['selected'],name)
  for role in ('original','candidate'):
    _,n,bits=function_extent(images[role],name)
    assert n==size and bits==data and metadata[role][name]==meta,(role,name)
symbols=list(metadata['candidate'])
pretty=subprocess.check_output(['c++filt'],input='\n'.join(symbols)+'\n',text=True).splitlines()
lookup=dict(zip(symbols,pretty,strict=True))
native=[name for name in symbols if 'DenseF16GEMMKernel<256,128,2,8,1,1,false,true,false,false,false,false,false,false>' in lookup[name].replace(' ','')]
assert len(native)==1
arms=dict(native=native[0])
for mode,role in enumerate(['matched-native64','global32','buffer32']):
  rows=[name for name in symbols if f'DenseF16SsmQ8AddressKernel<{mode},' in lookup[name].replace(' ','')]
  assert len(rows)==1
  arms[role]=rows[0]
native_meta=metadata['candidate'][arms['native']]
resources={}
for role,symbol in arms.items():
  meta=metadata['candidate'][symbol]
  assert meta['.wavefront_size']==32 and meta['.max_flat_workgroup_size']==256
  assert meta['.kernarg_segment_size']==160 and meta['.args']==native_meta['.args']
  assert meta['.group_segment_fixed_size']==49152
  start,size,_=function_extent(images['candidate'],symbol)
  text=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump','--mcpu=gfx1151',
      '--start-address='+str(start),'--stop-address='+str(start+size),'--disassemble-symbols='+symbol,'-d',str(images['candidate'])],text=True)
  (H/(role+'-ISA.txt')).write_text(text)
  counts=count_function(images['candidate'],symbol,text)
  assert counts['full_function_byte_coverage']
  assert sum(n for op,n in counts['instructions'].items() if op.startswith('v_wmma_f32_16x16x16_f16'))==64
  assert counts['instructions']['s_barrier']==2
  resources[role]=dict(symbol=symbol,metadata=meta,ISA=counts)
assert function_extent(images['candidate'],arms['native'])[2]==function_extent(images['candidate'],arms['matched-native64'])[2]
assert resources['buffer32']['ISA']['instructions'].get('buffer_load_b128',0)>0
assert resources['global32']['ISA']['instructions'].get('buffer_load_b128',0)==0
node=next(n for n in ast.parse((H.parent/'r155-ssm-input-late/isa-compare.py').read_text()).body
    if isinstance(n,ast.FunctionDef) and n.name=='functions')
scope=dict(struct=struct);exec(compile(ast.Module(body=[node],type_ignores=[]),'<retained ELF reader>','exec'),scope)
host={role:scope['functions'](obj) for role,obj in objects.items()}
public=[name for name in host['selected'] if name.startswith('lie_hip_qwen_')]
assert len(public)==12
assert all(host[role].get(name)==host['selected'][name] for role in ('original','candidate') for name in public)
testlog=(H/'CTest.log').read_text();assert '100% tests passed out of 4' in testlog
tests=[json.loads(line.split(': ',1)[1]) for line in testlog.splitlines() if re.match(r'^[1-4]: \{',line)]
assert len(tests)==4 and tests[0]==tests[2] and tests[1]==tests[3]
assert tests[0]['valid_shape_alignment_arms']==192 and tests[0]['pre_enqueue_refusals']==3840
assert tests[0]['sticky_failure_checks']==384 and tests[1]['reached_offset_checks']==1310720
paths=['kernels/hip/qwen_flash/f16_projection_body.inc','tools/qualification/ssm-q8-native-offset.h',
    'tools/qualification/ssm-q8-native-address-probe.h','tools/qualification/ssm-q8-native-address-probe.hip',
    'tools/qualification/ssm-q8-native-address-entry.inc','tools/qualification/test-ssm-q8-native-offset.c',
    'tools/qualification/test-ssm-q8-native-address-entry.cpp','tools/qualification/ssm_q8_native_address/CMakeLists.txt',
    'tools/qualification/ssm-q8-native-address-prepare.py','tools/qualification/ssm-q8-native-address-audit.py',
    'tools/qualification/ssm-q8-buffer-load.hpp','tools/qualification/ssm-q8-address.h','tools/qualification/ssm-probe-binding.h',
    'src/models/qwen_f16_projection.c','include/lie/qwen_f16_projection.h']
no_spills=all(r['metadata']['.private_segment_fixed_size']==r['metadata']['.vgpr_spill_count']==r['metadata']['.sgpr_spill_count']==0 for r in resources.values())
record=dict(passed=True,GPU_used=False,model_inference=False,performance_assessed=False,
    numerical_GPU_qualified=False,normal_default_changed=False,no_precision_change=True,
    matched_native_device_bytes_exact=True,native_host_entries_exact=12,selected_native_functions_exact=24,
    all_native_metadata_exact=True,original_CTA_barriers_preserved=2,original_WMMA_packets_preserved=64,
    exact_original_argument_frame_bytes=160,exact_original_argument_records=len(native_meta['.args']),
    no_spills=no_spills,resources=resources,CPU_CTests=4,ASan_UBSan_LSan=True,
    host_and_reached_offset_checks=tests[:2],legacy_body_modes_preserved=contracts,invalid_modes_refused=refused,
    objects={r:dict(path=str(p.relative_to(R)),sha256=sha(p)) for r,p in objects.items()},
    images={r:dict(path=str(p.relative_to(R)),sha256=sha(p),bytes=p.stat().st_size) for r,p in images.items()},
    source_sha256={n:sha(R/n) for n in paths},future_grant=False,
    next='Complete raw-byte alignment and full-array/FP64/graph numerical qualifier; time all three complete SSM operators only after correctness. No model/default inference from static resources.')
(H/'ISA-audit.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,no_spills=no_spills,
    resources={r:dict(VGPR=v['metadata']['.vgpr_count'],SGPR=v['metadata']['.sgpr_count'],LDS=v['metadata']['.group_segment_fixed_size'],scratch=v['metadata']['.private_segment_fixed_size'],packets=v['ISA']['instruction_packets']) for r,v in resources.items()})),flush=True)
