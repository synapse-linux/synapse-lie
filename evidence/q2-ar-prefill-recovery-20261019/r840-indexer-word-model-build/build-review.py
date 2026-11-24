# SPDX-License-Identifier: MIT
"""Independently replay actual tests, source inverse, archive and image checks."""
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import traceback


def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):return json.loads(p.read_bytes())


def check(root):
    assert all(os.environ.get(n)=='-1'for n in
        ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
    w=root/'workspace';sys.path.insert(0,str(w/'tools/qualification'))
    spec=importlib.util.spec_from_file_location('builder',w/'tools/qualification/indexer-word-model-build.py')
    b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
    c=b.inputs(w);receipt=read(w/'build/build-receipt.json')
    assert receipt['passed'] and receipt['numerical_GPU_compilations']==1
    assert receipt['shared_C17_compilations']==receipt['full_executor_compilations']==1
    assert not receipt['qualified_word_object_recompiled'] and not receipt['GPU_used']
    assert not receipt['model_inference'] and not receipt['normal_artifact_promoted']
    assert b.test_result(w/'build/CTest.xml')==receipt['actual_CTests']==30
    case=read(root/'build-case-result.json');assert case['actual_exit_code']==0 and not case['timed_out']
    composer=b.load(w,'indexer-word-model-compose')
    source,proof=composer.compose(w,(w/'inputs/selected-executor.cpp').read_bytes())
    cpp=w/'vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.cpp'
    assert cpp.read_bytes()==source and proof==receipt['shared_caller_composition']==read(w/'inputs/caller-composition.json')
    assert proof['inverse_exact'] and proof['edits']==3 and not proof['session_ABI_changed']
    assert cpp.with_suffix('.hpp').read_bytes()==(w/'inputs/selected-executor.hpp').read_bytes()
    assert (w/'build/contracts/model-caller/caller.inc').read_bytes()==composer.probe(w,source)
    commands=read(w/'build/commands.json');assert commands==receipt['journal'] and len(commands)==13
    assert all(x['actual_exit_code']==0 for x in commands)
    compiles=[x for x in commands if x['label'].startswith('compile-')and x['label']!='compile-contracts']
    assert len(compiles)==3
    for row in compiles:
        a=row['argv'];p=Path(a[a.index('-c')+1]);assert p.is_relative_to(w)
        if p.suffix=='.hip':
            assert p.name=='indexer_word_model.hip' and '--offload-arch=gfx1151'in a
            assert '--offload-host-only'not in a and '-std=c++20'in a
        elif p.suffix=='.c':assert p.name=='qwen_indexer_mark.c' and '-std=c17'in a
        else:
            assert p==cpp and '-std=c++20'in a and '-DLIE_QWEN_INDEXER_WORD_MODEL_DIAGNOSTIC=1'in a
    units=read(w/'build/contracts/compile_commands.json');counts=Counter()
    for row in units:
        p=Path(row['file']);counts[p.name]+=1
        a=shlex.split(row['command'])if 'command'in row else row['arguments']
        assert '-UNDEBUG'in a
        assert ('-std=c17'if p.suffix=='.c'else'-std=c++20')in a
        assert p.is_relative_to(w) and '--offload-arch=gfx1151'not in a
    assert counts==Counter({'qwen_indexer.c':10,'qwen_indexer_pair.c':10,'qwen_indexer_mark.c':10,
        'test_qwen_indexer_mark.c':2,'test-indexer-word-model-entry.cpp':2,
        'test-indexer-word-model-dispatch.cpp':6})
    assert b.scorer(w,w/'build/indexer_float_carry.hip.o',root/'independent-scorer-images')==receipt['scorer']
    abi=b.load(w,'q8-generic-cu-model-build').check_executor_compatibility(
        w/'build/original-executor-ABI.o',w/'build/executor.cpp.o')
    assert abi==receipt['retained_executor_ABI']
    archive=w/receipt['model_archive']['path'];assert sha(archive)==receipt['model_archive']['sha256']
    members=b.check_archive(w/'inputs/libgufo_qwen38_flash_next.a',archive)
    assert all(receipt['model_archive'][key]==value for key,value in members.items())
    binaries={}
    assert set(receipt['binaries'])=={'bench','server','captured'}
    for role,row in receipt['binaries'].items():
        p=w/row['path'];assert sha(p)==row['sha256']
        images=b.inspect_images(w,p,root/('independent-images-'+role),c,receipt['scorer'])
        assert images==row['images']
        binaries[role]=dict(sha256=sha(p),images=images['images'])
    assert not (w/'build/contracts/Testing/Temporary/LastTestsFailed.log').exists()
    return dict(passed=True,plan_sha256=sha(root/'plan.json'),actual_CTests=30,
        actual_contract_compile_units=40,actual_main_compile_units=3,
        numerical_GPU_compilations=1,qualified_word_object_recompiled=False,
        complete_source_inverse_exact=True,executor_header_and_retained_ABI_exact=True,
        scorer_full_machine_function_and_descriptor_exact=True,
        untouched_archive_members_and_complete_images_exact=True,binaries=binaries,
        GPU_used=False,model_inference=False,actual_model_launch_verified=False,
        model_performance_measured=False,normal_artifact_promoted=False,future_grant=False)


if __name__=='__main__':
    root=Path(sys.argv[1])
    try:result=check(root);code=0
    except BaseException as exc:
        result=dict(passed=False,plan_sha256=sha(root/'plan.json'),error=repr(exc),
            traceback=traceback.format_exc(),GPU_used=False,future_grant=False);code=1
    (root/'independent-review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result));raise SystemExit(code)
