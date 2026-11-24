# SPDX-License-Identifier: MIT
"""Two private masked HIP compiles and four real CTests; no GPU/model forward."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(Path(p).read_bytes())
TESTS={'ssm-epilogue-vector-entry-normal','ssm-epilogue-vector-entry-sanitized',
       'ssm-epilogue-vector-composition','ssm-epilogue-vector-audit-controls'}


def inputs(root):
    manifest=read(root/'source-inputs.json')
    for name,pin in manifest.items():
        p=root/name
        if not p.is_file() or p.is_symlink() or p.stat().st_size!=pin['bytes'] or sha(p)!=pin['sha256']:
            raise ValueError('Frozen SSM source/control input differs: '+name)
    contract=read(root/'input-contract.json')
    if (sha(root/'inputs/native.o')!=contract['native_object_sha256'] or
            sha(root/'inputs/native.hsaco')!=contract['native_image_sha256']):
        raise ValueError('Wrong imported native SSM control')
    return contract


def tests(path):
    rows=ET.parse(path).getroot().findall('testcase')
    if len(rows)!=len(TESTS) or {r.get('name')for r in rows}!=TESTS:
        raise ValueError('Missing or extra actual SSM CTest cases')
    if any(r.get('status','run')!='run' or any(r.find(t)is not None
           for t in ('failure','error','skipped'))for r in rows):
        raise ValueError('SSM CTest failed or skipped')
    return len(rows)


def commands(path):
    rows=read(path)
    hip=[r for r in rows if Path(r['file']).suffix=='.hip']
    if len(hip)!=2 or any(Path(r['file']).name!='ssm-epilogue-vector-probe.hip'for r in hip):
        raise ValueError('Unexpected numerical translation units')
    roles=set()
    for r in rows:
        argv=shlex.split(r['command']) if 'command'in r else r['arguments']
        suffix=Path(r['file']).suffix
        standard='-std=c17' if suffix=='.c'else'-std=c++20'
        if standard not in argv:raise ValueError('Required C17/C++20 standard missing')
        if suffix=='.hip':
            if ('-mcumode'in argv or '--offload-arch=gfx1151'not in argv or
                    '-ffast-math'not in argv or '-fno-finite-math-only'not in argv):
                raise ValueError('Private SSM target/math flags differ')
            out=argv[argv.index('-o')+1]
            role='sentinel'if'ssm_epilogue_vector_sentinel.dir'in out else'candidate'if'ssm_epilogue_vector_candidate.dir'in out else None
            if role is None or role in roles:raise ValueError('Duplicate/missing private numerical role')
            roles.add(role)
        elif Path(r['file']).name not in {'test-entry.cpp','qwen_f16_projection.c','qwen_ssm_component.c'}:
            raise ValueError('Unexpected host source compiled')
    if roles!={'sentinel','candidate'} or len(rows)!=8:
        raise ValueError('Actual compile-unit coverage differs')
    return rows


def build(root):
    root=Path(root).resolve()
    if not all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES')):
        raise ValueError('GPU visibility must be masked')
    contract=inputs(root)
    out=root/'build';out.mkdir(exist_ok=False)
    journal=[]
    def run(name,argv,timeout=1200):
        with(out/(name+'.stdout')).open('xb')as stdout,(out/(name+'.stderr')).open('xb')as stderr:
            p=subprocess.run(argv,cwd=root,stdout=stdout,stderr=stderr,timeout=timeout)
        journal.append(dict(name=name,argv=argv,actual_exit_code=p.returncode))
        (out/'commands.json').write_text(json.dumps(journal,indent=2)+'\n')
        if p.returncode:raise SystemExit(p.returncode)
    cmake=out/'private'
    run('configure',['/usr/bin/cmake','-S',str(root/'tools/qualification/ssm_epilogue_vector'),
        '-B',str(cmake),'-G','Ninja','-DCMAKE_BUILD_TYPE=Release',
        '-DCMAKE_HIP_ARCHITECTURES=gfx1151','-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
        '-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
        '-DPython3_EXECUTABLE=/usr/bin/python3'])
    run('compile',['/usr/bin/cmake','--build',str(cmake),'--parallel','2'])
    run('CTest',['/usr/bin/ctest','--test-dir',str(cmake),'--output-on-failure',
        '--output-junit',str(out/'private-tests.xml')])
    n=tests(out/'private-tests.xml');compiled=commands(cmake/'compile_commands.json')
    objects={}
    for role in ('candidate','sentinel'):
        found=list((cmake/'CMakeFiles'/('ssm_epilogue_vector_'+role+'.dir')).rglob('ssm-epilogue-vector-probe.hip.o'))
        if len(found)!=1:raise ValueError('Missing exact private SSM object: '+role)
        target=out/(role+'.o');shutil.copyfile(found[0],target);objects[role]=target
    run('static-audit',[sys.executable,'-B',str(root/'tools/qualification/ssm-epilogue-vector-audit.py'),
        '--native-object',str(root/'inputs/native.o'),'--sentinel-object',str(objects['sentinel']),
        '--candidate-object',str(objects['candidate']),'--contract',str(root/'input-contract.json'),
        '--output',str(out/'numerical-images')],300)
    audit=read(out/'numerical-images/ISA-audit.json')
    inputs(root)
    receipt=dict(passed=True,GPU_used=False,GPU_masked=True,model_inference=False,
        numerical_GPU_qualified=False,performance_measured=False,normal_default_changed=False,
        actual_private_HIP_compilations=2,selected_native_compilations=0,actual_CTests=n,
        source_manifest_sha256=sha(root/'source-inputs.json'),contract=contract,
        actual_compile_commands=compiled,journal=journal,static_audit=audit,
        sentinel_linked=False,client_linked=False,future_grant=False)
    (out/'build-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(dict(passed=True,actual_CTests=n,actual_private_HIP_compilations=2,
                         GPU_used=False,model_inference=False)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path)
    build(p.parse_args().root)
