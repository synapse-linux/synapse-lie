# SPDX-License-Identifier: MIT
"""Host-only completion of the retained Q2 build; no numerical recompilation."""
import importlib.util
from collections import Counter
import json
import os
from pathlib import Path
import shlex
import sys
from hip_codeobjects import extract_codeobjects

Q = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


driver = load('Q2_reused_numerical_build', Q / 'q2-feature64-build.py')
require, sha = driver.require, driver.sha


def validate_reused(root):
    contract, _ = driver.verify_inputs(root)
    retained = json.loads((root / 'inputs/retained-private-build.json').read_bytes())
    require(retained['GPU_masked'] is True and retained['original_window_passed'] is False and
            retained['private_HIP_and_8_CTests_passed'] is True and retained['source_plan_sha256'] ==
            '64768c52e0f947805673e5681813e05b5f107c3070cda2d29c60cf9cc5036b7e', 'Wrong retained build')
    for name, pin in retained['unchanged_source_sha256'].items():
        require(sha(root / name) == pin, 'Retained numerical/test source changed: ' + name)
    driver.common.verify_ctest(root / 'inputs/private-tests.xml', driver.TESTS)
    for role in ['candidate', 'sentinel']:
        require(sha(root / ('inputs/' + role + '.hip.o')) == retained['roles'][role]['object_sha256'] and
                sha(root / ('inputs/' + role + '.hsaco')) == retained['roles'][role]['image_sha256'], 'Retained private object changed')
    return contract, retained


def audit(root, output):
    inspector = load('Q2_actual_image_audit', root / 'tools/qualification/q2-feature64-images.py')
    roles = {}
    for role in ['native', 'sentinel', 'candidate']:
        prefix = 'native-routed' if role == 'native' else role
        roles[role] = inspector.inspect(root / ('inputs/' + prefix + '.hsaco'),
            root / ('inputs/' + prefix + '.hip.o'), role,
            readelf='/opt/rocm/llvm/bin/llvm-readelf', objdump='/opt/rocm/llvm/bin/llvm-objdump')
    result = inspector.compare(**roles)
    result['roles'] = {role: {k: v for k, v in row.items() if not k.startswith('_')} for role, row in roles.items()}
    with output.open('x') as stream:
        json.dump(result, stream, indent=2);stream.write('\n')
    return result


def build(root):
    contract, retained = validate_reused(root)
    require(all(os.environ.get(k) == '-1' for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES']), 'GPU masks required')
    require(Path(__file__).resolve().parents[2] == root, 'Run staged source')
    for pin in contract['installed_pins']:
        p = Path(pin['path'])
        require(p.stat().st_size == pin['bytes'] and sha(p) == pin['sha256'], 'SDK changed')
    out = root / 'build';out.mkdir(exist_ok=False)
    static = out / 'static-audit.json'
    inspected = audit(root, static)
    runlog = driver.common.CommandLog(root, out)
    run, tools = runlog.run, contract['tools']
    private = out / 'generated';private.mkdir()
    run('compose-fixture', [sys.executable,'-B',root/'tools/qualification/q2-feature64-compose.py',
        '--canonical',root/'kernels/hip/qwen_flash/routed.hpp','--output',private/'q2-feature64-generated.hpp',
        '--fixture',root/'tools/qualification/q2-wave-gpu.cpp','--fixture-output',private/'q2-feature64-gpu.cpp'])
    component = out / 'component'
    args = [tools['cmake'],'-G','Ninja','-S',root/'tools/qualification/q2_feature64_component','-B',component,
        '-DCMAKE_BUILD_TYPE=RelWithDebInfo','-DCMAKE_C_COMPILER='+tools['cc'],'-DCMAKE_CXX_COMPILER='+tools['cxx'],
        '-DLIE_STATIC_AUDIT='+str(static),'-DLIE_STATIC_AUDIT_SHA256='+sha(static),
        '-DLIE_GENERATED_FIXTURE='+str(private/'q2-feature64-gpu.cpp')]
    for role, prefix in [('NATIVE','native-routed'),('CANDIDATE','candidate')]:
        obj=root/('inputs/'+prefix+'.hip.o')
        args+=['-DLIE_'+role+'_OBJECT='+str(obj),'-DLIE_'+role+'_OBJECT_SHA256='+sha(obj)]
    run('configure-component',args)
    cdb = json.loads((component/'compile_commands.json').read_bytes())
    require(len(cdb)==3 and sorted(Path(r['file']).suffix for r in cdb)==['.c','.cpp','.cpp'], 'Numerical compilation requested')
    for row in cdb:
        if Path(row['file']).suffix=='.cpp':
            a=shlex.split(row['command'])
            require([a[i+1] for i,v in enumerate(a) if v=='-include']==['chrono','array'] and
                    '-fno-fast-math' in a and '-ffp-contract=off' in a and '-std=c++20' in a,'Wrong host fixture compilation flags')
    commands=run('Ninja-component-commands',[tools['ninja'],'-C',component,'-t','commands','lie-q2-feature64-qualify'])
    rows=[shlex.split(line) for line in commands.read_text().splitlines() if line.strip()]
    native,candidate=root/'inputs/native-routed.hip.o',root/'inputs/candidate.hip.o'
    require(len([r for r in rows if str(native) in r and str(candidate) in r])==1 and
            all(str(root/'inputs/sentinel.hip.o') not in r and not any(v.endswith('.hip') for v in r) for r in rows),
            'Sentinel linked or numerical rebuild requested')
    run('build-component',[tools['cmake'],'--build',component,'--parallel','2'])
    binary=component/'lie-q2-feature64-qualify'
    found=extract_codeobjects(binary,out/'linked-images')
    expected=[inspected['roles'][r]['image_sha256'] for r in ['native','candidate']]
    require(Counter(sha(p) for p in found)==Counter(expected),'Linked images differ')
    capture=out/'metadata-capture-disabled';capture.mkdir()
    for role,prefix in [('parent','native-routed'),('candidate','candidate')]:
        (capture/('expected-'+role+'.hsaco')).write_bytes((root/('inputs/'+prefix+'.hsaco')).read_bytes())
    info=run('masked-build-info',[binary,'--build-info'],extra_env={'LIE_DIAG_CODEOBJECT_DIRECTORY':str(capture)})
    require(json.loads(info.read_bytes())==dict(synthetic=True,model_inference=False,target='gfx1151',operator='q2-feature64',
        timing_conditioning_calls=2,timing_repeats=8,performance_assessed=False),'Wrong metadata client')
    require(len(list(capture.iterdir()))==2,'Metadata triggered GPU capture')
    validate_reused(root)
    receipt=dict(passed=True,actual_new_numerical_compilations=0,retained_private_numerical_compilations=2,
        actual_new_host_compilations=3,retained_actual_CTests=8,source_manifest_sha256=contract['source_manifest_sha256'],
        static_audit_sha256=sha(static),roles=inspected['roles'],commands=runlog.commands,
        binary=dict(path=str(binary.relative_to(root)),bytes=binary.stat().st_size,sha256=sha(binary)),
        linked_image_sha256=sorted(expected),sentinel_linked=False,selected_native_recompiled=False,
        GPU_used=False,model_inference=False,numerical_arrays_or_graphs_qualified=False,
        loaded_images_verified=False,performance_measured=False,future_grant=False)
    (out/'build-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return receipt


if __name__ == '__main__':
    build(Path(__file__).resolve().parents[2])
