# SPDX-License-Identifier: MIT
"""Reject wrong compiler provenance and replay the actual package locally."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shlex
import tempfile

H=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


b=load('normal_hint_builder',H/'build-normal.py')
refusals=[]


def reject(name,call):
    try:call()
    except (AssertionError,ValueError,KeyError,TypeError):refusals.append(name)
    else:raise AssertionError('Invalid future build input accepted: '+name)


roles={'numeric':('q8-weight-cache-hint-probe.hip',['-std=c++20','-mcumode','-O3','-ffast-math','-fno-finite-math-only']),
    'policy':('qwen_q8_cu_policy.c',['-std=c17','-DLIE_QWEN_Q8_CU_MODE_ENABLED=1','-DLIE_QWEN_Q8_WEIGHT_HINT_ENABLED=1']),
    'observer':('qwen_kernel_plan.c',['-std=c17']),
    'submit':('qwen_q8_cu_submit.c',['-std=c17']),
    'residency':('q8_cu_residency.hip',['-std=c++20','--offload-host-only']),
    'executor':('executor.cpp',['-std=c++20','-DLIE_QWEN_Q8_CU_MODE_ENABLED=1'])}
fixture=[]
for role,(name,flags)in roles.items():
    argv=['clang',*flags,'-c','/fixture/'+name,'-o','objects/'+role+'.o']
    fixture.append(dict(file='/fixture/'+name,command=shlex.join(argv),directory='/fixture'))
assert set(b.select_commands(fixture))==set(roles)
for index,row in enumerate(fixture):
    reject('missing-'+str(index),lambda i=index:b.select_commands(fixture[:i]+fixture[i+1:]))
    reject('duplicate-'+str(index),lambda r=row:b.select_commands([*fixture,r]))
for role,flag in [('numeric','-mcumode'),('numeric','-O3'),('numeric','-ffast-math'),
    ('numeric','-fno-finite-math-only'),('policy','-std=c17'),('observer','-std=c17'),
    ('submit','-std=c17'),('residency','--offload-host-only'),
    ('policy','-DLIE_QWEN_Q8_WEIGHT_HINT_ENABLED=1'),
    ('policy','-DLIE_QWEN_Q8_CU_MODE_ENABLED=1'),('executor','-DLIE_QWEN_Q8_CU_MODE_ENABLED=1')]:
    bad=copy.deepcopy(fixture);i=list(roles).index(role)
    args=shlex.split(bad[i]['command']);args.remove(flag);bad[i]['command']=shlex.join(args)
    reject(role+'-missing-'+flag,lambda bad=bad:b.select_commands(bad))
for option in ('-o','-c'):
    bad=copy.deepcopy(fixture);bad[0]['command']+=' '+option+' duplicate'
    reject('ambiguous-'+option,lambda bad=bad:b.select_commands(bad))
contract=read(H/'contract.json')
recipe=contract['qualified_executor_recipe']
target=Path('/tmp/not-executed-normal-workspace')
actual=b.host_recipe(recipe['argv'],recipe['workspace'],target,
    target/'vendor-selected/executor.cpp',target/'build/executor.cpp.o')
assert actual[actual.index('-c')+1]==str(target/'vendor-selected/executor.cpp')
assert actual[actual.index('-o')+1]==str(target/'build/executor.cpp.o')
assert [a for a in actual if a.startswith('-O')]==[a for a in recipe['argv']if a.startswith('-O')]
assert not any(recipe['workspace']in a for a in actual)
for defect in ('compiler','standard','source','output'):
    args=list(recipe['argv'])
    if defect=='compiler':args[0]='unexpected-compiler'
    if defect=='standard':args.remove('-std=c++20')
    if defect=='source':args+=['-c','duplicate.cpp']
    if defect=='output':args+=['-o','duplicate.o']
    reject('recipe-'+defect,lambda args=args:b.host_recipe(args,recipe['workspace'],target,target/'x.cpp',target/'x.o'))
assert len(b.expected_tests())==38
for mode in ('normal','sanitized'):
    for kind in ('matrix-scope','http-errors','hint-plan'):
        assert 'q8-cu-'+kind+'-'+mode in b.expected_tests()
worker=load('normal_hint_worker',H/'build-case.py')
export=read(H/'workspace-export.json')
archive=H/'package/workspace.tar.gz';manifest=H/'package/workspace-inputs.json'
assert sha(archive)==export['package_sha256'] and sha(manifest)==export['manifest_sha256']
inventory=read(manifest)
assert set(n for n in inventory if n.endswith(('.hsaco','.o','.a','.gguf')))=={'qualified-hint.hsaco'}
with tempfile.TemporaryDirectory(prefix='lie-normal-package-check-')as temp:
    destination=Path(temp)/'workspace'
    worker.unpack(archive,inventory,destination)
    assert all(sha(destination/n)==pin['sha256']for n,pin in inventory.items())
    assert sha(destination/'build-normal.py')==sha(H/'build-normal.py')
    assert sha(destination/'tools/qualification/q8_cu_normal/CMakeLists.txt')==sha(H.parents[2]/'tools/qualification/q8_cu_normal/CMakeLists.txt')
    assert sha(destination/'vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.cpp')==contract['expected_executor_sha256']
    assert sha(destination/'qualified-hint.hsaco')==contract['qualified_hint_image_sha256']
    assert read(destination/'contract.json')==contract
out=dict(passed=True,CPU_only=True,GPU_used=False,remote_access=False,compiler_executed=False,
    executed_CMake=False,executed_CTest=False,rejected_compiler_or_recipe_mutations=len(refusals),
    mutation_names=refusals,actual_frozen_package_unpacked_and_rehashed=True,input_files=len(inventory),
    actual_qualified_hint_reference_preserved=True,no_model_payload_or_unplanned_objects=True,
    actual_source_matched=True,expected_future_CTests=38,normal_build_executed=False,
    source_sha256={n:sha(H/n)for n in ('build-normal.py','prepare.py','build-review.py','test-normal-method.py')},
    package_sha256=sha(archive),manifest_sha256=sha(manifest),future_grant=False)
(H/'normal-method-checks.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
