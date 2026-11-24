# SPDX-License-Identifier: MIT
"""Local host C++20 type checks against the exact read-only remote SDK headers."""
from pathlib import Path
import hashlib,json,os,subprocess
H=Path(__file__).resolve().parent;ROOT=H.parents[2]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
sdk=json.loads((H/'sdk-header-manifest.json').read_bytes());assert sdk['passed']and not sdk['remote_compile']and not sdk['GPU_API_calls']
for name,pin in sdk['files'].items():assert sha(H/'sdk-headers'/name)==pin['sha256']
base=json.loads((H.parent/'r786-q8-generic-cu-preparation/selected-generic-ISA-audit.json').read_bytes());assert base['passed']
stem='mul_mat_vec_q8_generic_cu';old='L14mul_mat_vec_q8';native=base['native_symbol'];assert native.count(old)==1
symbol=native.replace(old,'L'+str(len(stem))+stem)
common=['c++','-std=c++20','-Wall','-Wextra','-Werror','-pedantic-errors','-fno-fast-math','-ffp-contract=off',
 '-D__HIP_PLATFORM_AMD__=1','-DLIE_GENERIC_Q8_CU_SYMBOL="'+symbol+'"',
 '-isystem',str(H/'sdk-headers'),'-Iinclude','-Itests/hip','-fsyntax-only']
commands=[]
for index,name in enumerate(['tools/qualification/q8-generic-cu-gpu.cpp','tools/qualification/capture-loaded-main.cpp']):
 command=[*common,name];r=subprocess.run(command,cwd=ROOT,capture_output=True,timeout=90)
 row=dict(argv=command,actual_exit_code=r.returncode,stdout=r.stdout.decode(),stderr=r.stderr.decode())
 with(H/f'host-typecheck-graph-records-{index}.json').open('x')as f:json.dump(row,f,indent=2);f.write('\n')
 commands.append(row);print(json.dumps(dict(command=index,actual_exit_code=r.returncode,stderr=row['stderr'])),flush=True)
 assert r.returncode==0,row
proof=dict(passed=True,actual_host_CXX20_typechecks=2,actual_commands=commands,
 exact_remote_SDK_headers=True,SDK_header_count=len(sdk['files']),SDK_manifest_sha256=sha(H/'sdk-header-manifest.json'),
 candidate_symbol_expected=symbol,candidate_symbol_actually_emitted_verified=False,
 HIP_device_compile=False,HIP_link=False,GPU_API_calls=False,GPU_numerics=False,GPU_graphs=False,
 performance_measured=False,local_CMake_CTest=False,
 source_sha256={n:sha(ROOT/n)for n in ['tools/qualification/q8-generic-cu-gpu.cpp',
 'tools/qualification/q8-encoded-fixture.h','tools/qualification/q8-encoded-reference.h',
 'tools/qualification/q8_generic_cu_component/CMakeLists.txt','tools/qualification/capture-loaded-main.cpp',
 'tests/hip/fixture_resources.hpp']})
with(H/'host-typechecks-graph-records.json').open('x')as f:json.dump(proof,f,indent=2);f.write('\n')
