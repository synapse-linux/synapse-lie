# SPDX-License-Identifier: MIT
"""Link the complete SSM client from saved numerical objects; no kernel compile."""
import hashlib,json,os
from pathlib import Path
import shlex,subprocess,sys
import xml.etree.ElementTree as ET

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_bytes())


def inputs(root):
    for name,pin in read(root/'source-inputs.json').items():
        p=root/name
        if not p.is_file()or p.is_symlink()or p.stat().st_size!=pin['bytes']or sha(p)!=pin['sha256']:
            raise ValueError('Frozen SSM link input differs: '+name)
    contract=read(root/'input-contract.json')
    for name,pin in contract['objects'].items():
        if sha(root/name)!=pin:raise ValueError('Imported SSM object/archive differs: '+name)
    native=subprocess.check_output(['ar','p',str(root/'inputs/native-control.a'),'f16_projection.hip.o'])
    if hashlib.sha256(native).hexdigest()!=contract['native_object_sha256']:
        raise ValueError('Selected native archive contains a different SSM control')
    return contract


def inspect(root,output):
    from hip_codeobjects import verify_expected_codeobjects,extract_codeobjects
    contract=inputs(root);binary=root/'build/client/lie-ssm-epilogue-vector-qualify'
    roles={role:dict(path=str(root/('inputs/expected-'+role+'.hsaco')),
        symbol=contract['symbols']['native'if role=='parent'else'candidate'],
        function_sha256=contract['function_sha256'][role])for role in ('parent','candidate')}
    images=verify_expected_codeobjects(binary,output,roles)
    if images['parent']['expected_image_sha256']==images['candidate']['expected_image_sha256']:
        raise ValueError('Private and native SSM images must remain distinct')
    for p in output.glob('co*.hsaco'):
        if sha(p)==contract['sentinel_image_sha256']:
            raise ValueError('Unlinked extraction sentinel appeared in client')
    return images


def link(root):
    root=Path(root).resolve()
    if not all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES')):
        raise ValueError('GPU visibility must be masked')
    contract=inputs(root);out=root/'build';out.mkdir(exist_ok=False);journal=[]
    def run(name,argv,timeout=600):
        with(out/(name+'.stdout')).open('xb')as stdout,(out/(name+'.stderr')).open('xb')as stderr:
            p=subprocess.run(argv,cwd=root,stdout=stdout,stderr=stderr,timeout=timeout)
        journal.append(dict(name=name,argv=argv,actual_exit_code=p.returncode))
        (out/'commands.json').write_text(json.dumps(journal,indent=2)+'\n')
        if p.returncode:raise SystemExit(p.returncode)
    cmake=out/'client'
    args=['/usr/bin/cmake','-S',str(root/'tools/qualification/ssm_epilogue_vector_component'),
        '-B',str(cmake),'-G','Ninja','-DCMAKE_BUILD_TYPE=Release',
        '-DCMAKE_HIP_ARCHITECTURES=gfx1151','-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
        '-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
        '-DPython3_EXECUTABLE=/usr/bin/python3']
    for role,name in [('OBJECT','candidate.o'),('NATIVE_ARCHIVE','native-control.a'),('MATRIX_ARCHIVE','native-matrix.a')]:
        p=root/'inputs'/name;args+=['-DLIE_SSM_'+role+'='+str(p),'-DLIE_SSM_'+role+'_SHA256='+sha(p)]
    for role,symbol in contract['symbols'].items():args.append('-DLIE_SSM_'+role.upper()+'_SYMBOL='+symbol)
    run('configure',args);run('compile-host-client',['/usr/bin/cmake','--build',str(cmake),'--parallel','2'])
    run('new-qualification-CTest',['/usr/bin/ctest','--test-dir',str(cmake),'--output-on-failure',
        '-R','^ssm-epilogue-vector-qualification-composition$','--output-junit',str(out/'new-tests.xml')])
    tests=ET.parse(out/'new-tests.xml').getroot().findall('testcase')
    if (len(tests)!=1 or tests[0].get('name')!='ssm-epilogue-vector-qualification-composition' or
        tests[0].get('status','run')!='run' or any(tests[0].find(t)is not None for t in ('failure','error','skipped'))):
        raise ValueError('New full SSM checker CTest failed or skipped')
    compiled=read(cmake/'compile_commands.json')
    if len(compiled)!=2 or {Path(r['file']).name for r in compiled}!={'ssm-epilogue-vector-gpu.cpp','capture-loaded-main.cpp'}:
        raise ValueError('Unexpected numerical or host compilation')
    for row in compiled:
        argv=shlex.split(row['command'])
        if '-std=c++20'not in argv or '-fno-fast-math'not in argv or '-ffp-contract=off'not in argv:
            raise ValueError('Synthetic host oracle arithmetic flags differ')
    sys.path.insert(0,str(root/'tools/qualification'))
    images=inspect(root,out/'linked-images');binary=cmake/'lie-ssm-epilogue-vector-qualify'
    run('masked-build-info',[str(binary),'--build-info'],20)
    info=read(out/'masked-build-info.stdout')
    expected=dict(synthetic=True,model_inference=False,target='gfx1151',operator='ssm-epilogue-vector',
        rows=2048,full_kernel_ABI=True,native_tail_cases_separate=True,performance_assessed=False)
    if info!=expected:raise ValueError('Complete SSM client identity differs')
    inputs(root)
    receipt=dict(passed=True,GPU_used=False,model_inference=False,numerical_GPU_qualified=False,
        performance_measured=False,new_numerical_compilations=0,actual_host_compilations=2,
        retained_private_HIP_compilations=2,retained_actual_CTests=4,actual_new_CTests=1,
        sentinel_linked=False,exact_linked_images=images,journal=journal,
        binary=dict(path='build/client/lie-ssm-epilogue-vector-qualify',sha256=sha(binary),
            bytes=binary.stat().st_size,build_info=info),symbols=contract['symbols'],
        normal_default_changed=False,future_grant=False)
    (out/'build-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(dict(passed=True,new_numerical_compilations=0,actual_host_compilations=2,actual_new_CTests=1)))


if __name__=='__main__':link(sys.argv[1])
