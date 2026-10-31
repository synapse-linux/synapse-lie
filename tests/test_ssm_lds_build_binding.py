# SPDX-License-Identifier: MIT
"""Inspect actual generated owner flags; configuration is not HIP execution."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

root=Path(__file__).resolve().parents[1]
output=Path(sys.argv[1]).resolve()
output.mkdir(exist_ok=False,parents=True)
source=root/'cmake/gufo-runtime/CMakeLists.txt'
text=source.read_text()
start=text.index('option(LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC')
block=text[start:text.index('foreach(file IN LISTS LIE_QWEN_NUMERICAL_SOURCES)',start)]
assert all(os.environ.get(k)=='-1' for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
cases=[
    ('normal',True,'gfx1151',False,False,False,(1,1,1)),
    ('unoptimized',False,'gfx1151',False,False,False,(0,0,0)),
    ('other-device',True,'gfx1100',False,False,False,(0,0,0)),
    ('buffer-comparison',True,'gfx1151',True,False,False,(0,0,0)),
    ('attention-comparison',True,'gfx1151',False,True,False,(0,0,0)),
    ('layout-comparison',True,'gfx1151',False,False,True,(1,0,0)),
    ('hc-comparison',True,'gfx1151',False,False,False,(1,1,0)),
    ('other-comparison',True,'gfx1151',False,False,False,(1,1,0)),
    ('invalid-layout-device',True,'gfx1100',False,False,True,None),
    ('invalid-layout-unoptimized',False,'gfx1151',False,False,True,None),
    ('invalid-both-comparisons',True,'gfx1151',True,False,True,None),
    ('invalid-layout-attention',True,'gfx1151',False,True,True,None),
]
records=[]
for name,optimized,arch,buffer,attention,layout,expected in cases:
    folder=output/name;folder.mkdir()
    (folder/'empty.cpp').write_text('// SPDX-License-Identifier: MIT\nint lie_binding_probe;\n')
    config='''# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_ssm_binding LANGUAGES CXX)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
'''+f'''set(LIE_ROOT "{root}")
set(LIE_QWEN_Q2_OPTIMIZED {'ON' if optimized else 'OFF'})
set(LIE_HIP_ARCHITECTURE "{arch}")
set(LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC {'ON' if buffer else 'OFF'} CACHE BOOL "")
set(LIE_QWEN_SSM_LDS_COLOUR_MODEL_DIAGNOSTIC {'ON' if layout else 'OFF'} CACHE BOOL "")
set(LIE_QWEN_ATTENTION_FIXED_SURFACE_MODEL_DIAGNOSTIC {'ON' if attention else 'OFF'})
set(LIE_QWEN_HC_UP_PANEL_MODEL_DIAGNOSTIC {'ON' if name=='hc-comparison' else 'OFF'} CACHE BOOL "")
set(LIE_OTHER_MODEL_DIAGNOSTIC {'ON' if name=='other-comparison' else 'OFF'})
'''+'''set(owner "${LIE_ROOT}/kernels/hip/qwen_flash/attention_fixed_surface.hip")
set(hc "${LIE_ROOT}/kernels/hip/qwen_flash/hc.hip")
set_source_files_properties("${owner}" "${hc}" PROPERTIES LANGUAGE CXX)
add_library(gufo_qwen38_flash_next OBJECT "${owner}" "${hc}" "${CMAKE_CURRENT_SOURCE_DIR}/empty.cpp")
'''
    combined='''
include("${LIE_ROOT}/cmake/qwen-hc-up-panel-delivery.cmake")
lie_qwen_hc_up_panel_bind_target(gufo_qwen38_flash_next "${LIE_ROOT}")
get_target_property(actual_sources gufo_qwen38_flash_next SOURCES)
foreach(source IN LISTS actual_sources)
  if(source MATCHES "[.]hip$")
    set_source_files_properties("${source}" PROPERTIES LANGUAGE CXX)
  endif()
endforeach()
'''
    (folder/'CMakeLists.txt').write_text(config+block+combined)
    p=subprocess.run(['cmake','-G','Ninja','-S',str(folder),'-B',str(folder/'build')],capture_output=True,timeout=60)
    (folder/'configure.log').write_bytes(p.stdout+p.stderr)
    if expected is None:
        assert p.returncode==1 and b'requires isolated optimized gfx1151' in p.stderr,(name,p.returncode)
        records.append(dict(case=name,actual_exit_code=p.returncode,expected_refusal=True))
        continue
    assert p.returncode==0,(name,p.returncode)
    rows=json.loads((folder/'build/compile_commands.json').read_bytes())
    panel=optimized and arch=='gfx1151' and not (buffer or attention or layout or name=='other-comparison')
    suffix='/hc-up-panel-view.hip' if panel else '/attention_fixed_surface.hip'
    owner=next(r for r in rows if r['file'].endswith(suffix))
    assert sum(r['file'].endswith(suffix) for r in rows)==1
    other=next(r for r in rows if r['file'].endswith('/empty.cpp'))
    args=shlex.split(owner['command'])
    for key,want in zip(('Q8_BUFFER','LDS_COLOUR','GRID4_FIXED'),expected,strict=True):
        assert f'-DLIE_QWEN_SSM_{key}_ENABLED={want}' in args,(name,key,args)
    assert ('-DLIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC=1' in args)==buffer
    assert ('-DLIE_QWEN_SSM_LDS_COLOUR_MODEL_DIAGNOSTIC=1' in args)==layout
    assert 'LIE_QWEN_SSM_' not in other['command']
    if expected[2]:
        body=folder/'build/lie-ssm-grid4/ssm-grid4-fixed-body.inc'
        assert hashlib.sha256(body.read_bytes()).hexdigest()=='42f80424b6e5a522bd6a8d9bb8f466f669c4ef2d0a606f7a2ddd77708a11478f'
        declaration=(folder/'build/lie-ssm-grid4/ssm-grid4-fixed-kernel.inc').read_bytes()
        assert b'DenseF16SsmGrid4FixedKernel(' in declaration
        assert b'lie_qualify_ssm_grid4_fixed' not in declaration
        assert panel and not any(r['file'].endswith('/attention_fixed_surface.hip') for r in rows)
    records.append(dict(case=name,actual_exit_code=0,owner_definitions=[a for a in args if a.startswith('-DLIE_QWEN_SSM_')],HC_panel_owner=panel,unrelated_source_unchanged=True))
record=dict(passed=True,GPU_used=False,HIP_compilation_executed=False,
    full_product_configure_claimed=False,production_binding_block_executed=True,
    root_CMake_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),cases=records)
(output/'result.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,generated_owner_cases=len(records))))
