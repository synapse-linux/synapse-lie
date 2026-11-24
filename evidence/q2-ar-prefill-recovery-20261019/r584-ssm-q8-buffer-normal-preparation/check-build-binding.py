# SPDX-License-Identifier: MIT
"""Execute the actual root CMake binding block; inspect generated owner flags."""
from pathlib import Path
import hashlib,json,os,shlex,subprocess
H=Path(__file__).resolve().parent;R=H.parents[2]
B=R/'build/q2-ssm-q8-buffer-normal-r584'
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
source=R/'cmake/gufo-runtime/CMakeLists.txt';text=source.read_text()
start=text.index('option(LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC')
end=text.index('foreach(file IN LISTS LIE_QWEN_NUMERICAL_SOURCES)',start)
block=text[start:end];records=[]
cases=[('normal',True,'gfx1151',False,False,1),('unoptimized',False,'gfx1151',False,False,0),
    ('other-device',True,'gfx1100',False,False,0),('private',True,'gfx1151',True,False,0),
    ('attention-private',True,'gfx1151',False,True,0),('invalid-private',True,'gfx1100',True,False,None)]
for name,optimized,arch,diagnostic,attention,expected in cases:
    folder=B/('binding-'+name);folder.mkdir(exist_ok=False)
    (folder/'empty.cpp').write_text('// SPDX-License-Identifier: MIT\nint lie_source_binding_probe;\n')
    cmake='''# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(owned_source_binding LANGUAGES CXX)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
'''+f'''set(LIE_ROOT "{R}")
set(LIE_QWEN_Q2_OPTIMIZED {'ON'if optimized else'OFF'})
set(LIE_HIP_ARCHITECTURE "{arch}")
set(LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC {'ON'if diagnostic else'OFF'} CACHE BOOL "")
set(LIE_QWEN_ATTENTION_FIXED_SURFACE_MODEL_DIAGNOSTIC {'ON'if attention else'OFF'})
'''+'''# Configuration-only view, never a HIP compile or GPU qualification.
set(owner "${LIE_ROOT}/kernels/hip/qwen_flash/attention_fixed_surface.hip")
set_source_files_properties("${owner}" PROPERTIES LANGUAGE CXX)
add_library(gufo_qwen38_flash_next OBJECT "${owner}" "${CMAKE_CURRENT_SOURCE_DIR}/empty.cpp")
'''
    (folder/'CMakeLists.txt').write_text(cmake+block)
    p=subprocess.run(['cmake','-G','Ninja','-S',str(folder),'-B',str(folder/'build')],capture_output=True,text=True,timeout=60)
    (H/('binding-'+name+'.log')).write_text(p.stdout+p.stderr)
    if expected is None:
        assert p.returncode==1 and 'requires isolated optimized gfx1151'in p.stderr
        records.append(dict(case=name,actual_exit_code=p.returncode,expected_refusal=True));continue
    assert p.returncode==0,(name,p.stderr)
    rows=json.loads((folder/'build/compile_commands.json').read_text())
    owner=next(r for r in rows if r['file'].endswith('/attention_fixed_surface.hip'))
    sibling=next(r for r in rows if r['file'].endswith('/empty.cpp'))
    args=shlex.split(owner['command']);definitions=[a for a in args if a.startswith('-DLIE_QWEN_SSM_Q8_BUFFER_')]
    assert '-DLIE_QWEN_SSM_Q8_BUFFER_ENABLED='+str(expected)in definitions,(name,definitions)
    assert ('-DLIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC=1'in definitions)is diagnostic
    assert 'LIE_QWEN_SSM_Q8_BUFFER_'not in sibling['command']
    records.append(dict(case=name,actual_exit_code=p.returncode,owner_definitions=definitions,
        unrelated_source_has_no_definition=True,HIP_compilation_executed=False))
out=dict(passed=True,GPU_used=False,production_binding_block_executed=True,
    generated_owner_commands_inspected=True,HIP_compilation_executed=False,
    canonical_full_product_configure=False,cases=records,
    root_CMake_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),future_grant=False)
(H/'build-binding-result.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,cases=len(records),owner_binding_verified=True)),flush=True)
