# SPDX-License-Identifier: MIT
"""One masked SSM CU compile, complete static audit and native-archive qualifier."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

W=Path(__file__).resolve().parent
assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_bytes())
contract=read(W/'input-contract.json')
for name,row in contract['input_sha256'].items():
    assert sha(W/name)==row,name
commands=[]
def run(name,argv,timeout=600):
    with (W/(name+'.stdout')).open('xb')as out,(W/(name+'.stderr')).open('xb')as err:
        child=subprocess.run(argv,cwd=W,stdout=out,stderr=err,timeout=timeout)
    commands.append(dict(name=name,argv=argv,actual_exit_code=child.returncode))
    (W/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
    if child.returncode:raise SystemExit(child.returncode)

def configure(source,build):
    return ['/usr/bin/cmake','-S',str(W/source),'-B',str(build),'-G','Ninja',
        '-DCMAKE_BUILD_TYPE=Release','-DCMAKE_HIP_ARCHITECTURES=gfx1151',
        '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
        '-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm',
        '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON','-DPython3_EXECUTABLE=/usr/bin/python3']

def test_suite(build,names,out):
    run(out,['/usr/bin/ctest','--test-dir',str(build),'--output-on-failure',
        '--output-junit',str(W/(out+'.xml'))])
    cases=ET.parse(W/(out+'.xml')).getroot().findall('testcase')
    assert {r.attrib['name']for r in cases}==set(names)and len(cases)==len(names)
    assert all(r.get('status','run')=='run'and not any(r.find(t)is not None for t in ('failure','error','skipped'))for r in cases)
    return len(cases)

numerical=W/'numerical-build'
run('numerical-configure',configure('tools/qualification/ssm_stage32',numerical))
run('numerical-build',['/usr/bin/cmake','--build',str(numerical),'--parallel','2'])
ntest=test_suite(numerical,{'ssm-stage32-entry-normal','ssm-stage32-entry-sanitized',
    'ssm-stage32-composition','ssm-stage32-audit-controls','ssm-stage32-address-normal','ssm-stage32-address-sanitized'},'numerical-CTest')
compiled=read(numerical/'compile_commands.json')
hip=[r for r in compiled if Path(r['file']).suffix=='.hip']
assert len(hip)==1 and Path(hip[0]['file']).name=='ssm-stage32-probe.hip'
flags=shlex.split(hip[0].get('command',''))or hip[0]['arguments']
assert '-mcumode'not in flags and '-ffast-math'in flags and '-fno-finite-math-only'in flags
assert all(Path(r['file']).name in {'ssm-stage32-probe.hip','test-entry.cpp',
    'qwen_f16_projection.c','qwen_ssm_component.c','test-ssm-stage32-address.c'}for r in compiled)
objects=list(numerical.rglob('ssm-stage32-probe.hip.o'));assert len(objects)==1
shutil.copyfile(objects[0],W/'candidate.o')
native_archive=W/contract['native_archive']['path']
matrix_archive=W/contract['matrix_archive']['path']
with(W/'native.o').open('xb')as out:
    subprocess.run(['ar','p',str(native_archive),'f16_projection.hip.o'],stdout=out,check=True)
assert sha(W/'native.o')==contract['native_object_sha256']
sys.path.insert(0,str(W/'tools/qualification'))
spec=importlib.util.spec_from_file_location('ssm_cu_build_audit',W/'tools/qualification/ssm-stage32-audit.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
audit=m.audit(W/'native.o',W/'candidate.o',contract,W/'numerical-images',
    '/opt/rocm/llvm/bin/llvm-readelf','/opt/rocm/llvm/bin/llvm-objdump')
for role,arm in [('parent','native'),('candidate','candidate')]:
    shutil.copyfile(W/'numerical-images'/(arm+'-images/co00.hsaco'),W/('expected-'+role+'.hsaco'))

client=W/'client-build'
args=configure('tools/qualification/ssm_stage32_component',client)
for role,path in [('OBJECT',W/'candidate.o'),('NATIVE_ARCHIVE',native_archive),('MATRIX_ARCHIVE',matrix_archive)]:
    args.extend(['-DLIE_SSM_'+role+'='+str(path),'-DLIE_SSM_'+role+'_SHA256='+sha(path)])
for role,key in [('NATIVE','parent'),('CANDIDATE','candidate'),('BOUNDARY','boundary'),('CANDIDATE_BOUNDARY','candidate_boundary')]:
    args.append('-DLIE_SSM_'+role+'_SYMBOL='+audit['function_symbols'][key])
run('qualifier-configure',args)
run('qualifier-build',['/usr/bin/cmake','--build',str(client),'--parallel','2'])
nclient=test_suite(client,{'ssm-stage32-qualification-composition','ssm-stage32-audit-controls'},'qualifier-CTest')
compiled_client=read(client/'compile_commands.json')
assert {Path(r['file']).name for r in compiled_client}=={'ssm-stage32-gpu.cpp','capture-loaded-main.cpp'}
assert len(compiled_client)==2
assert sha(native_archive)==contract['native_archive']['sha256']
assert sha(matrix_archive)==contract['matrix_archive']['sha256']
from hip_codeobjects import verify_expected_codeobjects
role_images={}
for role,arm in [('parent','native'),('candidate','candidate')]:
    role_images[role]=dict(path=str(W/('expected-'+role+'.hsaco')),
        symbol=audit['objects'][arm]['projection']['full_metadata']['.name'],
        function_sha256=audit['objects'][arm]['projection']['ISA']['code_sha256'])
binary=client/'lie-ssm-stage32-qualify'
images=verify_expected_codeobjects(binary,W/'linked-images',role_images)
info=subprocess.run([str(binary),'--build-info'],cwd=W,capture_output=True,timeout=20)
(W/'masked-build-info.stdout').write_bytes(info.stdout)
(W/'masked-build-info.stderr').write_bytes(info.stderr)
assert info.returncode==0
build_info=json.loads(info.stdout)
assert build_info==dict(synthetic=True,model_inference=False,target='gfx1151',operator='ssm-stage32',
    rows=2048,full_kernel_ABI=True,native_tail_cases_separate=True,performance_assessed=False)
receipt=dict(passed=True,GPU_used=False,GPU_masked=True,model_inference=False,
    performance_measured=False,numerical_GPU_qualified=False,
    numerical_translation_units_compiled=1,native_numerical_sources_recompiled=0,
    actual_CTests=ntest+nclient,commands=commands,static_audit=audit,
    exact_linked_images=images,contract=contract,
    binary=dict(path='client-build/lie-ssm-stage32-qualify',bytes=binary.stat().st_size,
        sha256=sha(binary),build_info=build_info),
    normal_default_changed=False,future_grant=False)
(W/'build-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(dict(passed=True,actual_CTests=ntest+nclient,GPU_used=False,native_recompiled=False)))
