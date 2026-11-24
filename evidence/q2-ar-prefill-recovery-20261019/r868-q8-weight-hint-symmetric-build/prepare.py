# SPDX-License-Identifier: MIT
"""Prepare a matched leaf-only Q8 link locally; never admit against a live Mini."""
import ast
import hashlib
import io
import json
from pathlib import Path
import tarfile

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
OLD = E / 'r863-q8-weight-hint-model-build'
PARENT = E / 'r790-mtp-matrix-views-normal-build-r2'
NATIVE = E / 'r757-q8-cu-normal-build-r6'
NUMERICAL = E / 'r860-q8-weight-cache-hint-finish'
REPAIR = E / 'r865-q8-weight-hint-symmetric-owner'
HTTP = E / 'r866-mini-context-server-build'
MINI = R / 'evidence/halo-q2-mini-nothink-mtp-20261107-r867'
LABEL = 'lie-q8-weight-hint-symmetric-build-20261107-r868'
SCHEMA = 'synapse-lie.q8-weight-hint-symmetric-build.v1'
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    assert not (H / 'package').exists(), 'No implicit capsule replacement'
    repair = read(REPAIR / 'host-checks.json')
    assert repair['passed'] and repair['actual_C17_test_executions'] == 30
    for name, pin in repair['source_sha256'].items():
        assert sha(R / name) == pin, name
    assert read(HTTP / 'verification.json')['passed']
    assert read(HTTP / 'external-check.json')['passed']
    hp = read(HTTP / 'masked-build-plan.json')
    hw = HTTP / hp['label'] / 'workspace'
    http_proof = read(hw / 'build/build-receipt.json')
    assert http_proof['passed'] and http_proof['all39_numerical_images_byte_identical']
    response = hw / 'build/response.c.o'
    remote = '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/'
    response_pin = dict(path=remote + hp['label'] + '/workspace/build/response.c.o',
                        sha256=sha(response), bytes=response.stat().st_size)
    pp = read(PARENT / 'masked-build-plan.json')
    pw = PARENT / pp['label'] / 'workspace'
    parent = read(pw / 'build-receipt.json')
    native_plan = read(NATIVE / 'masked-build-plan.json')
    nw = NATIVE / native_plan['label'] / 'workspace'
    for name in ['include/lie/qwen_vector.h', 'include/lie/hip_qwen_vector.h',
                 'src/models/qwen_vector.c', 'src/models/qwen_q8_cu_submit.c']:
        assert (R / name).read_bytes() == (nw / name).read_bytes(), name
    np = read(NUMERICAL / 'masked-build-plan.json')
    numerical = NUMERICAL / np['label'] / 'workspace/inputs/candidate.o'
    numerical_proof = read(NUMERICAL / np['label'] / 'workspace/build/build-receipt.json')
    assert sha(numerical) == '7214452cbef82fec231d9815e816ff773e792688431cab3fd0ee7190c8a367a8'
    refs = set()
    for role, recipe in parent['link_commands'].items():
        for name in recipe['argv']:
            if name.endswith(('.o', '.a')) and not name.startswith('-'):
                if role == 'server' and name == 'CMakeFiles/synapse-lie-server.dir/src/http/response.c.o':
                    continue
                refs.add(str(Path(name) if name.startswith('/') else Path(recipe['cwd']) / name))
    known = [(remote + pp['label'] + '/workspace', pw),
             (remote + native_plan['label'] + '/workspace', nw),
             (remote + 'lie-attention-tagged-normal-build-20261105-r718-r2/workspace', R)]
    pins = [response_pin]
    for name in sorted(refs):
        matches = [local / name.removeprefix(prefix + '/')
                   for prefix, local in known if name.startswith(prefix + '/')]
        assert len(matches) == 1 and matches[0].is_file(), name
        f = matches[0]
        pins.append(dict(path=name, bytes=f.stat().st_size, sha256=sha(f)))
    files = {'LICENSE', 'third_party/gufo-NOTICE', 'src/models/qwen_vector.c',
             'src/models/qwen_q8_cu_submit.c'}
    files.update(str(p.relative_to(R)) for p in (R / 'include').rglob('*.h'))
    files.update('tools/qualification/' + n for n in [
        'q8-weight-cache-hint-model-submit.c', 'q8-weight-cache-hint-model-residency.hip',
        'test-q8-weight-cache-hint-model.c', 'test-q8-cu-mode-model-key.cpp',
        'q8_weight_cache_hint_model/CMakeLists.txt', 'q8-weight-cache-hint-probe.h',
        'q8-compact-scales-binding.h', 'q8-k-row-pairs-binding.h', 'q8-cu-mode-probe.h',
        'hip_codeobjects.py'])
    mapping = {name:R / name for name in files}
    mapping.update({'build-model.py': H / 'build-model.py', 'candidate.o': numerical,
                    'parent-build-receipt.json': pw / 'build-receipt.json'})
    fields = numerical_proof['numerical_audit']['roles']['candidate']
    contract = dict(retained_link_inputs=pins,
        parent_image_sha256=read(PARENT / 'contract.json')['expected_image_sha256'],
        candidate_object_sha256=sha(numerical), candidate_image_sha256=fields['image_sha256'],
        candidate_symbol=fields['notes']['fields']['.name'],
        qualified_HTTP_response_object=response_pin,
        qualified_HTTP_build_receipt_sha256=sha(hw / 'build/build-receipt.json'),
        exact_operator_qualification_sha256=sha(E / 'r861-q8-weight-cache-hint-component/decision.json'),
        actual_boundary_host_checks_sha256=sha(REPAIR / 'host-checks.json'),
        actual_selected_executor_source_sha256=sha(pw / 'vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.cpp'),
        source_sha256={n:sha(f) for n,f in mapping.items()
                       if f.suffix in ('.c', '.h', '.hip', '.cpp', '.py')},
        numerical_recompilation=False, model_executor_recompilation=False,
        leaf_wrap='lie_hip_qwen_q8_cu_mode_enqueue', matched_real_C17_owner=True)
    data = {n:f.read_bytes() for n,f in mapping.items()}
    data['contract.json'] = (json.dumps(contract, indent=2) + '\n').encode()
    (H / 'package').mkdir()
    with tarfile.open(H / 'package/workspace.tar.gz', 'w:gz') as archive:
        for name, bits in sorted(data.items()):
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(bits), 0o400
            archive.addfile(info, io.BytesIO(bits))
    manifest = {n:dict(bytes=len(b), sha256=hashlib.sha256(b).hexdigest())
                for n,b in sorted(data.items())}
    (H / 'package/workspace-inputs.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (H / 'contract.json').write_text(json.dumps(contract, indent=2) + '\n')
    old = read(OLD / 'validation-fixture.json')
    sdk = {p['path']:p for p in read(HTTP / 'validation-fixture.json')['installed_files']}
    for row in pins:
        if row['path'] in sdk:
            assert sdk[row['path']] == row
        sdk[row['path']] = row
    for name in ['build-controller.py', 'owned-build-helpers.py', 'helper-preservation.json',
                 'build-case.py', 'launch-build.py', 'drive-build.py', 'external-build-check.py',
                 'collect-build.py', 'safe-extraction.py', 'observe-live.py', 'test-build-method.py']:
        s = (OLD / name).read_text().replace(old['label'], LABEL).replace(old['schema'], SCHEMA)
        if name == 'build-controller.py':
            lines = s.splitlines(keepends=True)
            node = next(x for x in ast.parse(s).body if isinstance(x, ast.Assign) and
                        any(isinstance(y, ast.Name) and y.id == 'INSTALLED' for y in x.targets))
            lines[node.lineno-1:node.end_lineno] = ['INSTALLED = ' + repr(sorted(sdk)) + '\n']
            s = ''.join(lines)
        (H / name).write_text(s)
    old.update(label=LABEL, schema=SCHEMA, installed_files=[sdk[n] for n in sorted(sdk)],
        predecessor_pending=True, required_prior_window_label=MINI.name,
        required_prior_window_plan_sha256=sha(MINI / 'window-plan.json'),
        authorization='CPU-only preparation; no admission or remote work while original Mini R867 is active.')
    for name in old['local_inputs']:
        path = H / ('package/' + name if name.startswith('workspace') else name)
        old['local_inputs'][name] = str(path.relative_to(R))
        old['staged_sha256'][name], old['staged_sizes'][name] = sha(path), path.stat().st_size
    old['runner_source_sha256'] = sha(H / 'build-controller.py')
    old['local_source_inventory_sha256'] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    (H / 'validation-fixture.json').write_text(json.dumps(old, indent=2) + '\n')
    proof = dict(passed=True, CPU_only=True, GPU_used=False, remote_stage=False,
        actual_build=False, actual_CTests=False, admission=False, predecessor_pending=True,
        required_prior_window=MINI.name, files=len(data), unchanged_lifecycle_helpers=18,
        original_link_inputs=len(pins), archive_sha256=sha(H / 'package/workspace.tar.gz'),
        manifest_sha256=sha(H / 'package/workspace-inputs.json'),
        source_capsule_sha256=contract['source_sha256'], future_grant=False)
    (H / 'package-verification.json').write_text(json.dumps(proof, indent=2) + '\n')
    print(json.dumps({k:v for k,v in proof.items() if k != 'source_capsule_sha256'}))


if __name__ == '__main__':
    main()
