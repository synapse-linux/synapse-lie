# SPDX-License-Identifier: MIT
"""Build the shared private indexer model over the exact selected parent.

One existing four-query device body is recompiled with two enqueue entries.
The qualified word object and all other numerical/archive members are reused.
This driver is GPU-masked and never runs model inference.
"""
from collections import Counter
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

SCORER = '_ZN12_GLOBAL__N_128IndexerQueryFloatCarry4ScoreEPKfPK6__halfPfjPKjjjjj'
SCORER_FUNCTION = '56f9347baaaa62fd3f2236d27edf74fa0d62b9b0155bc2f81366726787a161cf'
SCORER_IMAGE = '77dbf1c1128ca7d2e3dbeb0364bb57e7c602bee628172c504c8e427e324a6527'
WORD_OBJECT = '84c5b5d0a3846cbe910390e81837c12c02473bbc869418ebf18c56628d4e5458'
WORD_IMAGE = 'a9bcc85901d4b2d5e25a9665f6051fccb4dc1c879397e5e41cb04b7dbeb836c3'
TESTS = {f'indexer-word-model-{kind}-{mode}' for kind in ('policy','entry')
    for mode in ('normal','sanitized')}
TESTS |= {f'indexer-word-model-{kind}-{mode}-{override}'
    for kind in ('private','normal','unqualified') for mode in ('normal','sanitized')
    for override in ('unset','0','1','invalid')}
TESTS |= {'indexer-word-model-composition','indexer-word-model-provider-recipe'}


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def load(root,name):
    spec=importlib.util.spec_from_file_location(name,root/'tools/qualification'/(name+'.py'))
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result


def inputs(root):
    c=read(root/'input-contract.json')
    if c['schema']!='lie.indexer-word-model-build.v1':
        raise ValueError('Wrong model build scope')
    for name,pin in read(root/'source-inputs.json').items():
        p=root/name
        if (Path(name).is_absolute() or '..' in Path(name).parts or p.is_symlink() or
                not p.resolve().is_relative_to(root.resolve()) or
                p.stat().st_size!=pin['bytes'] or sha(p)!=pin['sha256']):
            raise ValueError('Frozen model input differs: '+name)
    for row in c['retained_link_inputs']:
        p=Path(row['path'])
        if not p.is_file() or p.stat().st_size!=row['bytes'] or sha(p)!=row['sha256']:
            raise ValueError('Retained linker input differs: '+str(p))
    if sha(root/'inputs/qualified-word.o')!=WORD_OBJECT:
        raise ValueError('Qualified word object differs')
    if sha(root/'inputs/expected-scorer.hsaco')!=SCORER_IMAGE:
        raise ValueError('Selected scorer image differs')
    if sha(root/'inputs/expected-word.hsaco')!=WORD_IMAGE:
        raise ValueError('Qualified word image differs')
    return c


def test_result(path):
    rows=ET.parse(path).getroot().findall('testcase')
    if len(rows)!=30 or {v.get('name')for v in rows}!=TESTS or any(
        v.get('status','run')!='run' or any(v.find(k)is not None for k in
            ('failure','error','skipped')) for v in rows):
        raise ValueError('Actual CTest result missing, skipped or failed')
    return len(rows)


def scorer(root,obj,destination):
    from hip_codeobjects import extract_codeobjects
    from amdgpu_function_isa import function_extent,kernel_descriptor
    images=extract_codeobjects(obj,destination)
    if len(images)!=1:
        raise ValueError('Four-query translation unit has an unexpected module count')
    actual=images[0];original=root/'inputs/expected-scorer.hsaco'
    _,old_size,old_body=function_extent(original,SCORER)
    _,size,body=function_extent(actual,SCORER)
    if hashlib.sha256(old_body).hexdigest()!=SCORER_FUNCTION or body!=old_body or size!=old_size:
        raise ValueError('Recompiled scorer machine function differs from selected four-query body')
    _,before=kernel_descriptor(original,SCORER)
    _,after=kernel_descriptor(actual,SCORER)
    # Only the relocated relative entry address may differ. All numerical,
    # resource and ABI control bits must remain exact.
    if before[:16]+before[24:]!=after[:16]+after[24:]:
        raise ValueError('Recompiled scorer kernel descriptor controls differ')
    return dict(passed=True,image_sha256=sha(actual),image_bytes=actual.stat().st_size,
        symbol=SCORER,function_sha256=SCORER_FUNCTION,function_bytes=size,
        full_machine_function_exact=True,descriptor_except_relocation_exact=True)


def archive_members(path):
    return subprocess.check_output(['/usr/bin/ar','t',str(path)],text=True).splitlines()


def check_archive(original,actual):
    before=archive_members(original);after=archive_members(actual)
    changed={'executor.cpp.o','indexer_float_carry.hip.o'}
    added=['qualified-word.o','qwen_indexer_mark.c.o']
    if len(after)!=len(set(after)) or after!=before+added:
        raise ValueError('Private model archive member order/duplicates differ')
    for name in before:
        if name not in changed and subprocess.check_output(['/usr/bin/ar','p',str(original),name])!=\
                subprocess.check_output(['/usr/bin/ar','p',str(actual),name]):
            raise ValueError('Unrelated selected numerical/archive member changed: '+name)
    return dict(passed=True,original_members=len(before),members=len(after),
        changed_members=sorted(changed),added_members=added,all_other_members_exact=True)


def inspect_images(root,binary,destination,c,new_scorer):
    from hip_codeobjects import extract_codeobjects
    wanted=Counter(c['selected_image_sha256'])
    if wanted[SCORER_IMAGE]!=1:
        raise ValueError('Selected model does not contain exactly one four-query scorer')
    wanted.subtract([SCORER_IMAGE]);wanted+=Counter([new_scorer['image_sha256'],WORD_IMAGE])
    images=extract_codeobjects(binary,destination)
    actual=Counter(sha(p)for p in images)
    if actual!=wanted:
        raise ValueError('Complete private model images differ from selected/native/word contract')
    symbols=subprocess.check_output(['/usr/bin/nm','-g','--defined-only',str(binary)],text=True)
    for symbol in ('lie_qwen_indexer_mark_word_select','lie_hip_qwen_indexer_float_carry',
                   'lie_hip_qwen_indexer_float_carry_word'):
        if not any(line.endswith(' '+symbol)for line in symbols.splitlines()):
            raise ValueError('Shared C17/HIP model entry was not linked: '+symbol)
    return dict(passed=True,images=len(images),sha256_counts=dict(sorted(actual.items())),
        all_unrelated_images_exact=True,shared_C17_and_both_entries_linked=True)


def build(root):
    root=Path(root).resolve()
    if any(os.environ.get(k)!='-1'for k in
           ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES')):
        raise ValueError('Private model build must keep GPU visibility masked')
    c=inputs(root);parent=read(root/'inputs/selected-build-receipt.json')
    out=root/'build';out.mkdir(exist_ok=False);journal=[]
    def run(label,argv,cwd=root,timeout=600):
        argv=list(map(str,argv))
        with (out/(label+'.stdout')).open('xb')as so,(out/(label+'.stderr')).open('xb')as se:
            p=subprocess.run(argv,cwd=cwd,stdout=so,stderr=se,timeout=timeout)
        journal.append(dict(label=label,argv=argv,cwd=str(cwd),actual_exit_code=p.returncode))
        (out/'commands.json').write_text(json.dumps(journal,indent=2)+'\n')
        if p.returncode:raise SystemExit(p.returncode)
        print(json.dumps(dict(label=label,actual_exit_code=p.returncode)),flush=True)
    def remap(text):
        for before,after in sorted(c['include_mappings'].items(),key=lambda v:-len(v[0])):
            text=text.replace(before,str(root/after))
        return text
    sys.path.insert(0,str(root/'tools/qualification'))
    composer=load(root,'indexer-word-model-compose')
    generated,proof=composer.compose(root,(root/'inputs/selected-executor.cpp').read_bytes())
    cpp=root/'vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.cpp'
    if cpp.read_bytes()!=generated or proof!=read(root/'inputs/caller-composition.json'):
        raise ValueError('Actual private model composition differs')
    old_header=root/'inputs/selected-executor.hpp'
    if cpp.with_suffix('.hpp').read_bytes()!=old_header.read_bytes():
        raise ValueError('Private word path changed the shared model ABI')
    contracts=out/'contracts'
    run('configure-contracts',['/usr/bin/cmake','-G','Ninja','-S',
        root/'tools/qualification/indexer_word_model','-B',contracts,
        '-DCMAKE_BUILD_TYPE=Release','-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
        '-DPython3_EXECUTABLE=/usr/bin/python3',
        '-DLIE_INDEXER_SELECTED_EXECUTOR='+str(root/'inputs/selected-executor.cpp')])
    run('compile-contracts',['/usr/bin/cmake','--build',contracts,'--parallel','2'])
    run('actual-CTest',['/usr/bin/ctest','--test-dir',contracts,'--output-on-failure',
        '--output-junit',out/'CTest.xml'])
    ntests=test_result(out/'CTest.xml')
    numerical=out/'indexer_float_carry.hip.o'
    argv=[remap(v)for v in c['selected_scorer_compile_argv']]
    argv[0]='/opt/rocm/llvm/bin/clang++'
    argv[argv.index('-c')+1]=str(root/'kernels/hip/qwen_flash/indexer_word_model.hip')
    for flag,value in [('-o',numerical),('-MF',str(numerical)+'.d'),('-MT',numerical)]:
        argv[argv.index(flag)+1]=str(value)
    if '--offload-arch=gfx1151'not in argv or '--offload-host-only'in argv:
        raise ValueError('Wrong four-query numerical compilation scope')
    run('compile-four-query-host-and-device',argv)
    compiled_scorer=scorer(root,numerical,out/'compiled-scorer-images')
    policy=out/'qwen_indexer_mark.c.o'
    run('compile-C17-mark-policy',['/usr/bin/cc','-std=c17','-O2','-g','-fPIC',
        '-I'+str(root/'include'),'-c',root/'src/models/qwen_indexer_mark.c','-o',policy])
    executor=out/'executor.cpp.o'
    argv=[remap(v)for v in parent['normal_executor_compile_command']['argv']]
    argv[argv.index('-c')+1]=str(cpp);argv[argv.index('-o')+1]=str(executor)
    argv.insert(1,'-DLIE_QWEN_INDEXER_WORD_MODEL_DIAGNOSTIC=1')
    run('compile-shared-executor',argv)
    original_executor=out/'original-executor-ABI.o'
    original_executor.write_bytes(subprocess.check_output(['/usr/bin/ar','p',
        str(root/'inputs/libgufo_qwen38_flash_next.a'),'executor.cpp.o']))
    abi=load(root,'q8-generic-cu-model-build').check_executor_compatibility(original_executor,executor)
    archive=out/'libgufo_qwen38_flash_next.a';original=root/'inputs'/archive.name
    shutil.copyfile(original,archive)
    run('archive-shared-model',['/usr/bin/ar','r',archive,executor,numerical,
        root/'inputs/qualified-word.o',policy])
    members=check_archive(original,archive)
    binaries={};links={}
    replacements={c['selected_workspace']+'/'+parent['archives']['model']['path']:str(archive)}
    for role,recipe in parent['link_commands'].items():
        directory=out/role;directory.mkdir()
        argv=[replacements.get(x,x)for x in recipe['argv']]
        old_output=str(Path(recipe['argv'][recipe['argv'].index('-o')+1]).parent)
        for i,item in enumerate(argv):
            if i==argv.index('-o')+1 or item.startswith(('-Wl,-Map=','-Wl,--dependency-file=')):
                argv[i]=item.replace(old_output,str(directory))
        run('link-'+role,argv,recipe['cwd'])
        binary=Path(argv[argv.index('-o')+1])
        images=inspect_images(root,binary,out/('images-'+role),c,compiled_scorer)
        run('masked-'+role,[binary,'--help']if role=='server'else
            [binary,'--suite','core','--build-info'],timeout=20)
        binaries[role]=dict(path=str(binary.relative_to(root)),sha256=sha(binary),images=images)
        links[role]=dict(argv=argv,cwd=recipe['cwd'])
    inputs(root)
    receipt=dict(schema='lie.indexer-word-model-build-result.v1',passed=True,
        numerical_GPU_compilations=1,shared_C17_compilations=1,full_executor_compilations=1,
        actual_CTests=ntests,shared_caller_composition=proof,scorer=compiled_scorer,
        qualified_word_object_recompiled=False,retained_executor_ABI=abi,
        model_archive=dict(path=str(archive.relative_to(root)),sha256=sha(archive),**members),
        binaries=binaries,link_commands=links,journal=journal,GPU_used=False,
        model_inference=False,actual_model_selection_verified=False,
        model_performance_measured=False,normal_artifact_promoted=False,future_grant=False)
    (out/'build-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(dict(passed=True,actual_CTests=ntests,models_linked=len(binaries),
        scorer_machine_function_exact=True,GPU_used=False,model_inference=False)),flush=True)


if __name__=='__main__':
    build(sys.argv[1])
