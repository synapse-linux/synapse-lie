# SPDX-License-Identifier: MIT
"""Freeze owned sources and the imported control; no remote or GPU operation."""
import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shlex
import tarfile

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
E = H.parent


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    package = H / 'package'
    package.mkdir(exist_ok=False)
    native = json.loads((H / 'native-custody.json').read_bytes())
    assert native['passed'] and native['original_object_equals_selected_member']
    payloads = {}
    for base in ['include', 'kernels/hip']:
        for path in (ROOT / base).rglob('*'):
            if path.is_file() and path.suffix in ('.h', '.hpp', '.inc'):
                assert not path.is_symlink()
                payloads[str(path.relative_to(ROOT))] = path.read_bytes()
    # Reuse complete existing reader/helper dependency closure, with exact bytes.
    Q = ROOT / 'tools/qualification'
    for path in Q.iterdir():
        if path.is_file() and (path.suffix in ('.h', '.hpp') or
            (path.suffix == '.py' and ('q2' in path.name or path.name in
                ['q8-native-vector-custody.py', 'q8-generic-cu-build.py',
                 'amdgpu_function_isa.py', 'hip_codeobjects.py', 'review-attention-mask-union-run.py']))):
            payloads[str(path.relative_to(ROOT))] = path.read_bytes()
    for name in ['LICENSE', 'third_party/gufo-NOTICE', 'third_party/gufo-LICENSE',
                 'src/models/qwen_routed.c', 'tools/qualification/q2-wave-gpu.cpp',
                 'tools/qualification/capture-loaded-main.cpp', 'tools/qualification/test-q2-feature64-plan.c',
                 'tools/qualification/q2-feature64-probe.hip', 'tools/qualification/q2-feature64-sentinel.hip',
                 'tools/qualification/q2_feature64/CMakeLists.txt',
                 'tools/qualification/q2_feature64_build/CMakeLists.txt',
                 'tools/qualification/q2_feature64_component/CMakeLists.txt']:
        payloads[name] = (ROOT / name).read_bytes()
    payloads['inputs/native-custody.json'] = (H / 'native-custody.json').read_bytes()
    payloads['inputs/native-routed.hip.o'] = (H / 'inputs-r2/native-routed.hip.o').read_bytes()
    payloads['inputs/native-routed.hsaco'] = (H / 'inputs-r2/images/co00.hsaco').read_bytes()
    definitions = shlex.split(native['command']['variables']['DEFINES'])
    flags = shlex.split(native['command']['variables']['FLAGS'])
    definitions += [p for p in flags if p.startswith('-D')]
    flags = [p for p in flags if not p.startswith('-D') and p not in ('-O2', '-g', '-std=c++20', '--offload-arch=gfx1151')]
    text = '# SPDX-License-Identifier: MIT\nset(LIE_Q2_NATIVE_DEFINITIONS\n'
    text += ''.join('  ' + p.removeprefix('-D') + '\n' for p in definitions) + ')\nset(LIE_Q2_NATIVE_OPTIONS\n'
    text += ''.join('  ' + p + '\n' for p in flags) + ')\n'
    payloads['native-options.cmake'] = text.encode()
    payloads['build-normal.py'] = b'''# SPDX-License-Identifier: MIT
import importlib.util
from pathlib import Path
import sys
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root/'tools/qualification'))
spec=importlib.util.spec_from_file_location('Q2_private_build',root/'tools/qualification/q2-feature64-link.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
module.build(root)
'''
    prior = json.loads((E / 'r805-q8-generic-cu-build-retry/masked-build-plan.json').read_bytes())
    installed = list(prior['installed_files'])
    # Installed dependency only; never install or change the remote Python env.
    installed += [dict(path='/usr/lib/python3.14/site-packages/numpy/__init__.py', bytes=25720,
                       sha256='09295a80660f17925ae23765ce8cbd7ff7ceae968d5f2f89349f1cb74c0b9e11'),
                  dict(path='/usr/lib/python3.14/site-packages/numpy/_core/_multiarray_umath.cpython-314-x86_64-linux-gnu.so',
                       bytes=0, sha256='8e1e393f6f9d253d030f08374511491219f0c446afade33d9dc92e40a162b341')]
    old = json.loads((E / 'r777-attention-uniform-keys-component/window-plan.json').read_bytes())
    found = {r['path']: r for r in old['installed_files']}
    for i, row in enumerate(installed):
        if '/numpy/' in row['path']:
            assert found[row['path']]['sha256'] == row['sha256']
            installed[i] = found[row['path']]
    previous = E / 'r808-q2-feature64-build-retry'
    plan = json.loads((previous/'masked-build-plan.json').read_bytes())
    workspace = previous/plan['label']/'workspace'
    original = json.loads((workspace/'build/static-audit.json').read_bytes())
    assert original['passed'] and original['extraction_instruction_bytes_exact']
    old_inputs = json.loads((previous/'package/workspace-inputs.json').read_bytes())
    unchanged = {}
    for name in old_inputs:
        if name.startswith(('kernels/', 'include/', 'src/', 'tools/')) and name != 'tools/qualification/q2_feature64_component/CMakeLists.txt':
            assert name in payloads and sha(payloads[name]) == old_inputs[name]['sha256'], name
            unchanged[name] = old_inputs[name]['sha256']
    for role in ['candidate','sentinel']:
        row = original['roles'][role]
        for kind, suffix in [('object_path','.hip.o'),('path','.hsaco')]:
            path = workspace/Path(row[kind]).relative_to('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/'+plan['label']+'/workspace')
            payloads['inputs/'+role+suffix] = path.read_bytes()
    payloads['inputs/private-tests.xml'] = (workspace/'build/private-tests.xml').read_bytes()
    payloads['inputs/retained-private-build.json'] = (json.dumps(dict(GPU_masked=True,
        original_window_passed=False, private_HIP_and_8_CTests_passed=True,
        source_plan_sha256=sha((previous/'masked-build-plan.json').read_bytes()),
        unchanged_source_sha256=unchanged, roles=original['roles']),indent=2)+'\n').encode()
    rows = {name: dict(bytes=len(raw), sha256=sha(raw)) for name, raw in sorted(payloads.items())}
    payloads['source-inputs.json'] = (json.dumps(rows, indent=2) + '\n').encode()
    contract = dict(schema='lie.q2-feature64-build.v1', GPU_masked=True, model_inference=False,
                    future_grant=False, source_manifest_sha256=sha(payloads['source-inputs.json']),
                    installed_pins=installed,
                    tools=dict(cc='/usr/bin/cc', cxx='/usr/bin/c++', cmake='/usr/bin/cmake', ctest='/usr/bin/ctest',
                               ninja='/usr/bin/ninja', clang='/opt/rocm/llvm/bin/clang++'))
    payloads['build-contract.json'] = (json.dumps(contract, indent=2) + '\n').encode()
    assert len(rows) <= 1000 and sum(len(p) for p in payloads.values()) <= 32 * 1024**2
    inventory = {name: dict(bytes=len(raw), sha256=sha(raw)) for name, raw in sorted(payloads.items())}
    for name, raw in payloads.items():
        target = package / 'package-inputs' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
    (package / 'workspace-inputs.json').write_text(json.dumps(inventory, indent=2) + '\n')
    with (package / 'workspace.tar.gz').open('xb') as output:
        with gzip.GzipFile(fileobj=output, mode='wb', filename='', mtime=0) as zipped:
            with tarfile.open(fileobj=zipped, mode='w', format=tarfile.PAX_FORMAT) as archive:
                for name, raw in sorted(payloads.items()):
                    info = tarfile.TarInfo(name)
                    info.size, info.mode = len(raw), 0o644
                    archive.addfile(info, io.BytesIO(raw))
    report = dict(passed=True, files=len(inventory), bytes=sum(r['bytes'] for r in inventory.values()),
        archive_sha256=sha((package / 'workspace.tar.gz').read_bytes()),
        manifest_sha256=sha((package / 'workspace-inputs.json').read_bytes()),
        selected_native_recompiled=False, actual_HIP_compiled=False, GPU_used=False, future_grant=False)
    (package / 'workspace-export.json').write_text(json.dumps(report, indent=2) + '\n')
    fixture = dict(prior, schema='synapse-lie.q2-feature64-build.v1', label='lie-q2-feature64-link-20261106-r809',
                   installed_files=installed, authorization='CPU fixture only; not admission', test_fixture_only_not_admission=True)
    spec = importlib.util.spec_from_file_location('Q2_build_controller', H / 'build-controller.py')
    keeper = importlib.util.module_from_spec(spec);spec.loader.exec_module(keeper)
    for name in keeper.STAGED:
        path = package / name if name.startswith('workspace') else H / name
        fixture['local_inputs'][name] = str(path.relative_to(ROOT))
        fixture['staged_sha256'][name] = sha(path.read_bytes())
        fixture['staged_sizes'][name] = path.stat().st_size
    fixture['runner_source_sha256'] = sha((H / 'build-controller.py').read_bytes())
    keeper.validate(fixture)
    (H / 'validation-fixture.json').write_text(json.dumps(fixture, indent=2) + '\n')
    (H / 'preparation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
