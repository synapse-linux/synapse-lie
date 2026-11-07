# SPDX-License-Identifier: MIT
"""Build the shared normal hint delivery; this script requires masked admission."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def select_commands(database):
    names = dict(numeric='q8-weight-cache-hint-probe.hip', policy='qwen_q8_cu_policy.c',
                 observer='qwen_kernel_plan.c', submit='qwen_q8_cu_submit.c',
                 residency='q8_cu_residency.hip', executor='executor.cpp')
    selected = {}
    for role, name in names.items():
        rows = [r for r in database if Path(r['file']).name == name]
        if len(rows) != 1:
            raise ValueError('Missing or ambiguous actual public object: ' + role)
        row = rows[0]
        args = shlex.split(row['command'])
        if args.count('-o') != 1 or args.count('-c') != 1:
            raise ValueError('Ambiguous actual compilation coordinates')
        if role == 'numeric' and not {'-mcumode','-O3','-ffast-math','-fno-finite-math-only'}.issubset(args):
            raise ValueError('Qualified numerical flags missing')
        if role == 'residency' and '--offload-host-only' not in args:
            raise ValueError('Residency must remain host-only')
        if role in ('policy', 'observer', 'submit') and '-std=c17' not in args:
            raise ValueError('The shared owner must remain C17')
        if role in ('policy', 'executor') and '-DLIE_QWEN_Q8_CU_MODE_ENABLED=1' not in args:
            raise ValueError('Actual provider CU selection is not enabled')
        if role == 'policy' and '-DLIE_QWEN_Q8_WEIGHT_HINT_ENABLED=1' not in args:
            raise ValueError('Actual capability disagrees with the numerical leaf')
        selected[role] = dict(row, output=args[args.index('-o')+1])
    return selected


def host_recipe(argv, old_workspace, workspace, source, output):
    """Relocate one executed host recipe; never change its optimization flags."""
    if not argv or argv[0] != '/usr/bin/c++' or '-std=c++20' not in argv:
        raise ValueError('Executed C++20 recipe required')
    if argv.count('-c') != 1 or argv.count('-o') != 1:
        raise ValueError('Ambiguous source or output')
    result = [arg.replace(old_workspace, str(workspace)) for arg in argv]
    for i, arg in enumerate(result):
        if '/provider-source' in arg:
            suffix = arg.split('/provider-source', 1)[1]
            result[i] = ('-I' if arg.startswith('-I') else '') + str(workspace/'vendor-selected') + suffix
    result[result.index('-c')+1] = str(source)
    result[result.index('-o')+1] = str(output)
    return result


def expected_tests():
    names = {'q8-cu-normal-actual-key', 'q8-cu-policy', 'q8-cu-attention-policy',
             'q8-cu-attention-caller', 'q8-cu-caller-ON', 'q8-cu-caller-OFF',
             'q8-cu-caller-REPLAY', 'q8-cu-caller-GROUPED'}
    for mode in ('normal', 'sanitized'):
        names.update('q8-cu-' + kind + '-' + mode for kind in
                     ('matrix', 'hint-plan', 'matrix-scope', 'http-errors'))
        names.update('q8-cu-policy-' + delivery + '-' + mode for delivery in ('off','native','hint'))
        names.update(f'q8-cu-{mode}-{setting}-{state}' for setting in
                     ('unset','0','1','invalid') for state in ('ready','failed'))
    assert len(names) == 38
    return names


def main():
    W = Path(__file__).resolve().parent
    assert all(os.environ.get(k) == '-1' for k in
               ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
    c = read(W/'contract.json')
    for name, pin in read(W.parent/'workspace-inputs.json').items():
        assert sha(W/name) == pin['sha256'], name
    for pin in c['retained_link_inputs']:
        assert Path(pin['path']).stat().st_size == pin['bytes'] and sha(pin['path']) == pin['sha256']
    B = W/'build';B.mkdir()
    commands = []

    def run(name, argv, cwd=W):
        argv = list(map(str, argv))
        with (B/(name+'.stdout')).open('xb') as out, (B/(name+'.stderr')).open('xb') as err:
            child = subprocess.run(argv, cwd=cwd, stdout=out, stderr=err, timeout=600)
        commands.append(dict(name=name, argv=argv, cwd=str(cwd), actual_exit_code=child.returncode))
        (B/'commands.json').write_text(json.dumps(commands, indent=2)+'\n')
        if child.returncode:
            raise SystemExit(child.returncode)
        print(json.dumps(dict(name=name, actual_exit_code=0)), flush=True)

    run('canonical-caller', ['/usr/bin/cmake','-DREPOSITORY='+str(W),'-DQ8_NATIVE_SIGNATURE=ON',
        '-DLIE_HIP_ARCHITECTURE=gfx1151','-DLIE_QWEN_F32_PREFILL_ATTENTION=OFF',
        '-DOUTPUT_EXECUTOR='+str(B/'canonical-executor.cpp'),
        '-DOUTPUT_HEADER='+str(B/'canonical-executor.hpp'),'-P',W/'tests/qwen_q8_k_cooperative_recipe.cmake'])
    vendor = W/'vendor-selected'
    executor = vendor/'src/models/qwen38_flash_next/kernels/rocm/executor.cpp'
    assert sha(executor) == c['expected_executor_sha256'] == sha(B/'canonical-executor.cpp')
    assert (B/'canonical-executor.hpp').read_bytes() == (executor.parent/'executor.hpp').read_bytes()
    run('canonical-identity', ['/usr/bin/cmake','-DREPOSITORY='+str(W),
        '-DOUTPUT='+str(B/'provider-identity.txt'),'-P',W/'provider-identity.cmake'])
    identity = (B/'provider-identity.txt').read_text().strip()
    assert identity.startswith('q2-optimized-') and '\n' not in identity and '"' not in identity
    runtime = B/'runtime'
    run('configure-public-runtime', ['/usr/bin/cmake','-G','Ninja','-S',W/'cmake/gufo-runtime',
        '-B',runtime,'-DGUFO_SOURCE='+str(vendor),'-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++',
        '-DCMAKE_HIP_ARCHITECTURES=gfx1151','-DLIE_HIP_ARCHITECTURE=gfx1151','-DENGINE_ENABLE_HIP=ON',
        '-DLIE_QWEN_Q2_OPTIMIZED=ON','-DLIE_QWEN_F32_PREFILL_ATTENTION=OFF',
        '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON','-DCMAKE_BUILD_TYPE=RelWithDebInfo'])
    selected = select_commands(read(runtime/'compile_commands.json'))
    bound = runtime/'lie-q8-cu-mode/q8-cu-mode-bound.o'
    run('build-public-objects', ['/usr/bin/cmake','--build',runtime,'--parallel','2','--target',
        'lie_qwen_q8_cu_bound',*[r['output'] for role,r in selected.items() if role not in ('numeric','executor')]])
    objects = {role:runtime/r['output'] for role,r in selected.items() if role != 'executor'}
    assert all(p.is_file() for p in [bound,*objects.values()])
    for role in ('policy','observer','submit','residency'):
        assert '.hip_fatbin' not in subprocess.check_output(
            ['/opt/rocm/llvm/bin/llvm-readelf','-SW',str(objects[role])], text=True)
    sys.path.insert(0,str(W/'tools/qualification'))
    from hip_codeobjects import extract_codeobjects
    from amdgpu_function_isa import function_extent, kernel_descriptor
    import yaml
    images = extract_codeobjects(bound,B/'normal-hint-images')
    assert len(images) == 1
    hint = images[0]
    reference = W/'qualified-hint.hsaco'
    assert sha(reference) == c['qualified_hint_image_sha256']

    def metadata(name, image):
        run(name, ['/opt/rocm/llvm/bin/llvm-readelf','--notes',image])
        notes = (B/(name+'.stdout')).read_text()
        result = yaml.safe_load(notes[notes.index('amdhsa.kernels:'):].split('\n...')[0])['amdhsa.kernels']
        assert len(result) == 1
        return result[0]

    actual_metadata = metadata('actual-hint-metadata',hint)
    assert actual_metadata == metadata('qualified-hint-metadata',reference)
    _, size, body = function_extent(hint,c['hint_symbol'])
    assert size == c['qualified_hint_function_bytes'] and hashlib.sha256(body).hexdigest() == c['qualified_hint_function_sha256']
    actual_descriptor = kernel_descriptor(hint,c['hint_symbol'])[1]
    reference_descriptor = kernel_descriptor(reference,c['hint_symbol'])[1]
    # Each relative entry was validated against its exact ELF function.
    assert actual_descriptor[:16]+actual_descriptor[24:] == reference_descriptor[:16]+reference_descriptor[24:]
    run('extract-retained-residency',['/usr/bin/ar','p',c['archives']['model']['path'],'q8_cu_residency.hip.o'])
    retained_residency = B/'retained-q8_cu_residency.hip.o'
    shutil.copyfile(B/'extract-retained-residency.stdout',retained_residency)
    contracts = B/'contracts'
    run('configure-contracts', ['/usr/bin/cmake','-G','Ninja','-S',W/'tools/qualification/q8_cu_normal',
        '-B',contracts,'-DCMAKE_BUILD_TYPE=Release','-DCMAKE_HIP_ARCHITECTURES=gfx1151',
        '-DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++','-DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm',
        '-DLIE_Q8_CU_BOUND='+str(bound),'-DLIE_Q8_CU_BOUND_SHA256='+sha(bound),
        '-DLIE_Q8_CU_POLICY='+str(objects['policy']),'-DLIE_Q8_CU_POLICY_SHA256='+sha(objects['policy']),
        '-DLIE_Q8_CU_RESIDENCY='+str(retained_residency),'-DLIE_Q8_CU_RESIDENCY_SHA256='+sha(retained_residency)])
    run('build-contracts', ['/usr/bin/cmake','--build',contracts,'--parallel','2'])
    run('CTest', ['/usr/bin/ctest','--test-dir',contracts,'--output-on-failure','--output-junit',B/'tests.xml'])
    tests = ET.parse(B/'tests.xml').getroot().findall('.//testcase')
    assert len(tests) == 38 and {x.get('name') for x in tests} == expected_tests()
    assert all(x.get('status','run') == 'run' and all(x.find(t) is None for t in
               ('failure','error','skipped')) for x in tests)
    model = B/'model';model.mkdir()
    recipe = c['qualified_executor_recipe']
    argv = host_recipe(recipe['argv'],recipe['workspace'],W,executor,model/'executor.cpp.o')
    run('compile-shared-executor',argv)
    executor_command = dict(argv=argv,cwd=str(W))
    argv = [arg.replace('<WORKSPACE>',str(W)).replace('<CANONICAL_PROVIDER_NUMERICAL_ID>',identity)
            for arg in c['adapter_argv_template']]
    assert argv.count('-DLIE_MTP=1') == 1 and not any('GENERIC_CU_MODEL_SCREEN' in a for a in argv)
    run('compile-shared-adapter',argv)
    for obj in (model/'executor.cpp.o',model/'gufo.cpp.o'):
        assert '.hip_fatbin' not in subprocess.check_output(
            ['/opt/rocm/llvm/bin/llvm-readelf','-SW',str(obj)],text=True)
    adapter_command = dict(argv=argv,cwd=str(W))
    additions = dict(model=[model/'executor.cpp.o',bound,objects['policy']],
                     core=[objects['observer']], matrix=[objects['observer']], adapter=[model/'gufo.cpp.o'])
    archives = {}; replacements = {}
    for role, pin in c['archives'].items():
        old = Path(pin['path']);assert sha(old) == pin['sha256']
        destination = model/old.name;shutil.copyfile(old,destination)
        before = subprocess.check_output(['/usr/bin/ar','t',old],text=True).splitlines()
        assert len(before) == len(set(before))
        changed = {p.name for p in additions[role]}
        assert changed == set(c['expected_changed_members'][role])
        run('bind-shared-'+role,['/usr/bin/ar','r',destination,*additions[role]])
        after = subprocess.check_output(['/usr/bin/ar','t',destination],text=True).splitlines()
        assert after == before+[p.name for p in additions[role] if p.name not in before]
        assert len(after) == len(set(after))
        for name in before:
            if name not in changed:
                assert subprocess.check_output(['/usr/bin/ar','p',old,name]) == subprocess.check_output(
                    ['/usr/bin/ar','p',destination,name]),(role,name)
        for path in additions[role]:
            assert subprocess.check_output(['/usr/bin/ar','p',destination,path.name]) == path.read_bytes()
        replacements[str(old)] = str(destination)
        archives[role] = dict(path=str(destination.relative_to(W)),sha256=sha(destination),
                              changed_or_added_members=sorted(changed),other_members_exact=True)
    binaries = {};links = {};fatbins = {}
    for role, recipe in c['link_commands'].items():
        argv = []
        for item in recipe['argv']:
            absolute = str(Path(recipe['cwd'])/item) if not item.startswith(('/', '-')) else item
            argv.append(replacements.get(absolute,item))
        output = model/Path(argv[argv.index('-o')+1]).name
        argv[argv.index('-o')+1] = str(output)
        for i,item in enumerate(argv):
            if item.startswith('-Wl,-Map='):argv[i]='-Wl,-Map='+str(model/(role+'-link.map'))
            elif item.startswith('-Wl,--dependency-file='):argv[i]='-Wl,--dependency-file='+str(model/(role+'-link.d'))
        if role == 'server':
            old = 'CMakeFiles/synapse-lie-server.dir/src/http/response.c.o'
            assert argv.count(old) == 1
            argv[argv.index(old)] = c['HTTP_response']['path']
            assert sha(c['HTTP_response']['path']) == c['HTTP_response']['sha256']
        assert all(str(model/Path(pin['path']).name) in argv for pin in c['archives'].values())
        wraps = [arg for arg in argv if '--wrap=' in arg]
        assert wraps == (['-Wl,--wrap=main'] if role == 'captured' else [])
        run('link-normal-'+role,argv,recipe['cwd'])
        loaded = extract_codeobjects(output,B/('images-'+role))
        assert Counter(sha(p) for p in loaded) == Counter(c['original38_image_sha256'])+Counter([sha(hint)])
        fatbin = model/(role+'-fatbin.bin')
        run('fatbin-'+role,['/usr/bin/objcopy','-O','binary','--only-section=.hip_fatbin',output,fatbin])
        fatbins[role]=sha(fatbin)
        run('masked-'+role,[output,'--help'] if role == 'server' else [output,'--suite','core','--build-info'])
        binaries[role]=dict(path=str(output.relative_to(W)),sha256=sha(output),bytes=output.stat().st_size)
        links[role]=dict(argv=argv,cwd=recipe['cwd'])
    assert len(set(fatbins.values())) == 1 and set(binaries) == {'bench','server','captured'}
    for pin in c['retained_link_inputs']:
        assert sha(pin['path']) == pin['sha256']
    out=dict(passed=True,GPU_used=False,model_inference=False,actual_CTests=38,
        numerical_HIP_units_compiled=1,all38_original_images_exact=True,
        qualified_hint_function_and_metadata_exact=True,normal_hint_image_sha256=sha(hint),
        compiled_C17_capability_from_actual_public_provider=True,shared_bench_server_captured_provider=True,
        C17_submit_and_residency_members_unchanged=True,HTTP_fix_preserved=True,
        three_MTP_views_preserved=True,diagnostic_wrapper=False,provider_numerical_identity=identity,
        actual_public_compile_commands=selected,actual_executor_compile_command=executor_command,
        actual_adapter_compile_command=adapter_command,archives=archives,binaries=binaries,
        link_commands=links,shared_fatbin_sha256=next(iter(fatbins.values())),normal_hint_metadata=actual_metadata,
        qualified_hint_function_sha256=hashlib.sha256(body).hexdigest(),commands=commands,
        qualified_hint_descriptor_exact_except_validated_entry=True,
        retained_residency_key_tested_sha256=sha(retained_residency),
        source_sha256=c['source_sha256'],actual_normal_model_GPU_test=False,new_normal_PP_TG=False,
        normal_artifact_promoted=False,future_grant=False)
    (B/'build-receipt.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(dict(passed=True,actual_CTests=38,binaries=binaries,GPU_used=False)),flush=True)


if __name__ == '__main__':
    main()
