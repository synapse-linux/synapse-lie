# SPDX-License-Identifier: MIT
"""Link a matched shared-C17 Q8 model pair over exact qualified numeric objects.

Admission/retirement are supplied by the frozen external keeper. This driver
does not run a model, select a normal artifact, fetch dependencies or compile
a numerical GPU source. Compiler and linker recipes originate in retained
selected build evidence, and every untouched archive member stays exact.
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


def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):return json.loads(Path(path).read_bytes())


def inputs(root):
    contract=read(root/'input-contract.json')
    if contract['schema']!='lie.q8-generic-cu-model-build.v1':raise ValueError('Invalid build scope')
    for name,pin in read(root/'source-inputs.json').items():
        path=root/name
        if (not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root)
            or path.stat().st_size!=pin['bytes'] or sha(path)!=pin['sha256']):
            raise ValueError('Frozen model input differs: '+name)
    for row in contract['retained_link_inputs']:
        path=Path(row['path'])
        if not path.is_file() or path.stat().st_size!=row['bytes'] or sha(path)!=row['sha256']:
            raise ValueError('Retained link input differs: '+str(path))
    return contract


def module(root,name):
    spec=importlib.util.spec_from_file_location(name,root/'tools/qualification'/
        ('q8-generic-cu-model-compose.py' if name=='compose' else name+'.py'))
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result


def inspect_images(root,destination,binary,contract):
    from hip_codeobjects import extract_codeobjects
    paths=extract_codeobjects(binary,destination)
    actual=Counter(sha(p) for p in paths)
    expected=Counter(contract['selected_image_sha256'])+Counter([contract['candidate_image_sha256']])
    if actual!=expected or contract['sentinel_image_sha256'] in actual:
        raise ValueError('Complete selected/native/CU model images differ')
    return dict(images=len(paths),sha256_counts=dict(sorted(actual.items())),
        expected_native_and_candidate_exact=True,sentinel_linked=False)


def archive_members(path):return subprocess.check_output(['/usr/bin/ar','t',str(path)],text=True).splitlines()


def strong_executor_exports(path):
    """Preserve the link boundary consumed by retained objects such as batch."""
    rows=subprocess.check_output(['/usr/bin/nm','-g','--defined-only',str(path)],text=True).splitlines()
    names=[p[-1]for row in rows if len(p:=row.split())>=3 and p[-2]=='T']
    if not names:raise ValueError('No strong executor symbols')
    decoded=subprocess.run(['/usr/bin/c++filt'],input='\n'.join(names)+'\n',
        text=True,capture_output=True,check=True).stdout.splitlines()
    if len(names)!=len(decoded):raise ValueError('Executor symbol decoder lost rows')
    values={name:human for name,human in zip(names,decoded,strict=True)
            if human.startswith('gufo::models::qwen38_flash_next::rocm::Executor::')}
    if len(values)<20:raise ValueError('Incomplete executor ABI inventory')
    return values


def check_executor_compatibility(original,candidate):
    old,new=strong_executor_exports(original),strong_executor_exports(candidate)
    missing={name:human for name,human in old.items()if name not in new}
    if missing:raise ValueError('Retained executor ABI symbols missing: '+repr(missing))
    return dict(passed=True,original_strong_symbols=len(old),candidate_strong_symbols=len(new),
                all_original_strong_executor_symbols_preserved=True,
                original_symbols=old,candidate_object_sha256=sha(candidate))


def build(root):
    root=Path(root).resolve()
    if not all(os.environ.get(k)=='-1' for k in
               ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES')):
        raise ValueError('Model build requires masked GPU visibility')
    c=inputs(root);parent=read(root/'inputs/selected-build-receipt.json')
    out=root/'build';out.mkdir(exist_ok=False);journal=[]
    def run(label,argv,cwd=root,timeout=600):
        argv=[str(v) for v in argv]
        with (out/(label+'.stdout')).open('xb') as so,(out/(label+'.stderr')).open('xb') as se:
            p=subprocess.run(argv,cwd=cwd,stdout=so,stderr=se,timeout=timeout)
        journal.append(dict(label=label,argv=argv,cwd=str(cwd),actual_exit_code=p.returncode))
        (out/'commands.json').write_text(json.dumps(journal,indent=2)+'\n')
        if p.returncode:raise SystemExit(p.returncode)
        print(json.dumps(dict(label=label,actual_exit_code=p.returncode)),flush=True)
    sys.path.insert(0,str(root/'tools/qualification'))
    from hip_codeobjects import extract_codeobjects
    bound=out/'q8-generic-cu-bound.o'
    run('bind-qualified-object',['/usr/bin/objcopy',
        '--redefine-sym',c['candidate_symbol']+'=lie_qwen_q8_generic_cu_host_key',
        '--globalize-symbol=lie_qwen_q8_generic_cu_host_key',
        '--redefine-sym','lie_qualify_q8_generic_cu=lie_hip_qwen_q8_generic_cu_enqueue',
        root/'inputs/qualified-generic-cu.o',bound])
    images=extract_codeobjects(bound,out/'bound-images')
    if len(images)!=1 or sha(images[0])!=c['candidate_image_sha256']:
        raise ValueError('Host-symbol binding changed the qualified numerical image')
    global_symbols=subprocess.check_output(['/usr/bin/nm','-g','--defined-only',str(bound)],text=True)
    if not all(n in global_symbols for n in
        ('lie_qwen_q8_generic_cu_host_key','lie_hip_qwen_q8_generic_cu_enqueue')):
        raise ValueError('The real qualified host key/entry did not become public')
    native=root/'inputs/selected-executor.cpp'
    composer=module(root,'compose')
    composed,proof=composer.compose(native.read_bytes())
    if proof!=read(root/'inputs/caller-composition.json'):raise ValueError('Model caller composition differs')
    cpp=root/'vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.cpp'
    if cpp.read_bytes()!=composed:raise ValueError('Private executor differs from reversible composition')
    header,header_proof=composer.compose_header((root/'inputs/selected-executor.hpp').read_bytes())
    if header_proof!=read(root/'inputs/header-composition.json'):
        raise ValueError('Private Q8 semantic header composition differs')
    if cpp.with_suffix('.hpp').read_bytes()!=header:
        raise ValueError('Private executor header omits the ordinary-AR semantic boundary')
    c_objects={}
    template=shlex.split(parent['actual_public_compile_commands']['observer']['command'])
    def remap(text):
        for before,after in sorted(c['include_mappings'].items(),key=lambda v:-len(v[0])):
            text=text.replace(before,str(root/after))
        return text
    for relative in ['src/gpu_graphs.c','src/models/qwen_kernel_plan.c',
                     'src/models/qwen_q8_generic_cu.c','src/models/qwen_q8_generic_cu_submit.c']:
        obj=out/(Path(relative).name+'.o');argv=[remap(v) for v in template]
        argv[argv.index('-c')+1]=str(root/relative);argv[argv.index('-o')+1]=str(obj)
        if '-std=c17' not in argv:raise ValueError('C17 core compiler recipe differs')
        run('compile-'+Path(relative).stem,argv);c_objects[obj.name]=obj
    residency=out/'q8_generic_cu_residency.hip.o'
    host_template=shlex.split(parent['actual_public_compile_commands']['residency']['command'])
    argv=[remap(v) for v in host_template]
    argv[argv.index('-c')+1]=str(root/'kernels/hip/qwen_flash/q8_generic_cu_residency.hip')
    argv[argv.index('-o')+1]=str(residency)
    if '--offload-host-only' not in argv:raise ValueError('HIP bridge would compile a device source')
    run('compile-host-key-bridge',argv)
    for obj in [residency,*c_objects.values()]:
        if '.hip_fatbin' in subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','-SW',str(obj)],text=True):
            raise ValueError('Unexpected numerical module in host/core object')
    contracts=out/'contracts'
    run('configure-contracts',['/usr/bin/cmake','-G','Ninja','-S',
        root/'tools/qualification/q8_generic_cu_model','-B',contracts,
        '-DCMAKE_BUILD_TYPE=Release','-DPython3_EXECUTABLE=/usr/bin/python3',
        '-DLIE_Q8_GENERIC_BOUND='+str(bound),'-DLIE_Q8_GENERIC_BOUND_SHA256='+sha(bound),
        '-DLIE_Q8_GENERIC_RESIDENCY='+str(residency),'-DLIE_Q8_GENERIC_RESIDENCY_SHA256='+sha(residency)])
    run('compile-contracts',['/usr/bin/cmake','--build',contracts,'--parallel','2'])
    run('actual-CTest',['/usr/bin/ctest','--test-dir',contracts,'--output-on-failure',
        '--output-junit',out/'CTest.xml'])
    tests=ET.parse(out/'CTest.xml').getroot().findall('testcase')
    expected={f'q8-{kind}-{mode}' for mode in ('normal','sanitized') for kind in
        ('context','context-sticky','graph-original','matrix-original')}
    expected|={'q8-generic-actual-key','q8-generic-model-composition'}
    expected|={'q8-semantic-seams-normal','q8-semantic-seams-sanitized'}
    expected.add('q8-retained-executor-ABI')
    if {x.get('name') for x in tests}!=expected or len(tests)!=len(expected) or any(
        x.get('status','run')!='run' or any(x.find(t) is not None for t in ('failure','error','skipped')) for x in tests):
        raise ValueError('Focused actual model-delivery CTest failed, skipped or incomplete')
    original_executor=out/'original-executor-ABI.o'
    original_executor.write_bytes(subprocess.check_output(['/usr/bin/ar','p',
        str(root/'inputs/libgufo_qwen38_flash_next.a'),'executor.cpp.o']))
    result_archives={};binaries={};links={};compile_recipes={};compatibility={}
    for arm,enabled in [('control',0),('candidate',1)]:
        directory=out/arm;directory.mkdir();objects={}
        for role,recipe in [('executor',parent['normal_executor_compile_command']['argv']),
                            ('adapter',c['adapter_compile_argv'])]:
            argv=[remap(v) for v in recipe]
            if role=='executor':source=cpp;name='executor.cpp.o'
            else:source=root/'adapters/gufo.cpp';name='gufo.cpp.o'
            obj=directory/name;argv[argv.index('-c')+1]=str(source);argv[argv.index('-o')+1]=str(obj)
            argv.insert(1,'-DLIE_QWEN_Q8_GENERIC_CU_MODEL_SCREEN='+str(enabled))
            if not any(v.startswith('-std=') for v in argv):argv.insert(1,'-std=c++20')
            run('compile-'+arm+'-'+role,argv);objects[role]=obj
            compile_recipes[arm+'-'+role]=argv
        compatibility[arm]=check_executor_compatibility(original_executor,objects['executor'])
        (directory/'executor-ABI.json').write_text(json.dumps(compatibility[arm],indent=2)+'\n')
        archives={}
        for role,name in [('core','libgufo_core.a'),('matrix','liblie_qwen_matrix.a'),
                          ('model','libgufo_qwen38_flash_next.a'),('adapter','liblie_gufo.a')]:
            old=root/'inputs'/name;archive=directory/name;shutil.copyfile(old,archive)
            before=archive_members(old);additions=[]
            for obj in c_objects.values():
                if obj.name in before:additions.append(obj)
            if role in ('core','matrix'):additions.append(c_objects['qwen_q8_generic_cu.c.o'])
            if role=='model':additions.extend([objects['executor'],bound,residency,
                c_objects['qwen_q8_generic_cu_submit.c.o']])
            if role=='adapter':additions.append(objects['adapter'])
            if additions:run('archive-'+arm+'-'+role,['/usr/bin/ar','r',archive,*additions])
            changed={p.name for p in additions};after=archive_members(archive)
            if len(after)!=len(set(after)) or after!=before+[p.name for p in additions if p.name not in before]:
                raise ValueError('Unexpected archive member order/duplication')
            for name in before:
                if name not in changed and subprocess.check_output(['/usr/bin/ar','p',str(old),name])!=\
                    subprocess.check_output(['/usr/bin/ar','p',str(archive),name]):
                    raise ValueError('Unrelated selected archive member changed: '+name)
            archives[role]=dict(path=str(archive.relative_to(root)),sha256=sha(archive),
                changed_or_added_members=sorted(changed),other_members_exact=True)
        result_archives[arm]=archives;binaries[arm]={};links[arm]={}
        replacements={c['selected_workspace']+'/'+row['path']:str(root/archives[role]['path'])
            for role,row in parent['archives'].items()}
        replacements['liblie_gufo.a']=str(root/archives['adapter']['path'])
        for role,recipe in parent['link_commands'].items():
            argv=[replacements.get(x,x) for x in recipe['argv']]
            old_output=str(Path(recipe['argv'][recipe['argv'].index('-o')+1]).parent)
            for i,item in enumerate(argv):
                if i==argv.index('-o')+1 or item.startswith(('-Wl,-Map=','-Wl,--dependency-file=')):
                    argv[i]=item.replace(old_output,str(directory))
            # Force the same complete qualified module into both arms, without
            # forcing either arm to launch it or replacing any selected kernel.
            argv.insert(1,'-Wl,-u,lie_hip_qwen_q8_generic_cu_enqueue')
            run('link-'+arm+'-'+role,argv,recipe['cwd'])
            binary=Path(argv[argv.index('-o')+1])
            images=inspect_images(root,out/('images-'+arm+'-'+role),binary,c)
            run('masked-'+arm+'-'+role,[binary,'--help'] if role=='server' else
                [binary,'--suite','core','--build-info'],timeout=20)
            binaries[arm][role]=dict(path=str(binary.relative_to(root)),sha256=sha(binary),images=images)
            links[arm][role]=dict(argv=argv,cwd=recipe['cwd'])
    inputs(root)
    receipt=dict(schema='lie.q8-generic-cu-model-build-result.v1',passed=True,
        numerical_GPU_compilations=0,shared_C17_compilations=4,host_HIP_compilations=1,
        full_executor_and_adapter_compilations=4,actual_CTests=len(tests),
        actual_CTest_names=sorted(expected),bound_object_sha256=sha(bound),
        qualified_object_sha256=c['candidate_object_sha256'],candidate_image_sha256=c['candidate_image_sha256'],
        original_selected_images_exact=True,shared_caller_composition=proof,
        archives=result_archives,binaries=binaries,link_commands=links,
        model_compile_commands=compile_recipes,journal=journal,
        shared_caller_header_composition=header_proof,
        retained_executor_ABI=compatibility,
        GPU_used=False,model_inference=False,actual_model_selection_verified=False,
        model_performance_measured=False,normal_artifact_promoted=False,future_grant=False)
    (out/'build-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(dict(passed=True,actual_CTests=len(tests),numerical_GPU_compilations=0,
        model_inference=False,normal_artifact_promoted=False)),flush=True)


if __name__=='__main__':build(sys.argv[1])
