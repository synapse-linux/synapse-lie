# SPDX-License-Identifier: MIT
"""Package one private indexer build; this local fixture grants no admission."""
import ast
import copy
import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tarfile

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
OLD = E/'r812-ssm-epilogue-vector-build'
PREP = E/'r829-indexer-word-build-method-complete'
LABEL = 'lie-indexer-word-build-20261106-r830'
read = lambda p:json.loads(p.read_bytes())
sha = lambda raw:hashlib.sha256(raw).hexdigest()


def main():
    assert not (H/'preparation.json').exists()
    method = read(PREP/'final-checks.json');assert method['passed']
    for name, pin in read(PREP/'analysis.json')['source_sha256'].items():
        assert sha((R/name).read_bytes()) == pin, name
    for name, pin in method['additional_runner_source_sha256'].items():
        assert sha((R/name).read_bytes()) == pin, name
    previous = 'lie-ssm-epilogue-vector-build-20261106-r812'
    for name in ['build-controller.py', 'launch-build.py', 'drive-build.py',
                 'collect-build.py', 'external-build-check.py', 'safe-extraction.py',
                 'test-build-method.py', 'build-case.py']:
        text = (OLD/name).read_text()
        if name == 'build-controller.py':
            assert text.count(previous) == 1
            text = text.replace(previous, LABEL).replace(
                'synapse-lie.ssm-epilogue-vector-build.v1', 'synapse-lie.indexer-word-build.v1')
        elif name == 'external-build-check.py':
            assert text.count(previous) == 1;text = text.replace(previous, LABEL)
        (H/name).write_text(text)
    tree = ast.parse((H/'build-controller.py').read_bytes())
    embedded = [n.value.value for n in tree.body if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == 'HELPER_SOURCE' for t in n.targets)
        and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str)]
    assert len(embedded) == 1
    (H/'owned-build-helpers.py').write_text(embedded[0])
    bodies = {}
    for n in ast.parse(embedded[0]).body:
        if isinstance(n, ast.FunctionDef):
            body = ''.join(embedded[0].splitlines(keepends=True)[n.lineno-1:n.end_lineno])
            bodies[n.name] = sha(body.encode())
    assert bodies == read(OLD/'helper-preservation.json')['exact_function_bodies']
    (H/'helper-preservation.json').write_text(json.dumps(dict(exact_function_bodies=bodies,
        preserved_from=str(OLD.relative_to(R)), actual_lifecycle_changes=False), indent=2)+'\n')
    names = ['LICENSE', 'third_party/gufo-NOTICE', 'third_party/gufo-LICENSE',
        'include/lie/qwen_indexer_word.h', 'include/lie/qwen_indexer_pair.h',
        'include/lie/qwen_indexer.h', 'include/lie/qwen_launch.h', 'include/lie/gpu_launch.h',
        'src/models/qwen_indexer.c', 'src/models/qwen_indexer_pair.c',
        'kernels/hip/qwen_flash/indexer.hpp', 'tests/test_qwen_indexer_word.c',
        'tests/test_qwen_indexer_word_entry.cpp', 'tools/qualification/indexer-word-mark-compose.py',
        'tools/qualification/indexer-word-host-entry.py', 'tools/qualification/indexer-word-sentinel-compose.py',
        'tools/qualification/indexer-word-build.py', 'tools/qualification/indexer-word-audit.py',
        'tools/qualification/test-indexer-word-sentinel.py', 'tools/qualification/test-indexer-word-audit.py',
        'tools/qualification/test-indexer-word-build.py', 'tools/qualification/amdgpu_metadata.py',
        'tools/qualification/amdgpu_function_isa.py', 'tools/qualification/hip_codeobjects.py',
        'tools/qualification/indexer_word/header_probe.cpp', 'tools/qualification/indexer_word/CMakeLists.txt',
        'tools/qualification/indexer_word/native-ABI-fixture.json',
        'tools/qualification/indexer_word_build/CMakeLists.txt']
    payloads = {name:(R/name).read_bytes() for name in names}
    contract = read(PREP/'input-contract.json')
    raw = (R/'build/q2-indexer-query-reuse8-r514/expected-parent.hsaco').read_bytes()
    assert sha(raw) == contract['native_image_sha256']
    payloads['inputs/native.hsaco'] = raw
    payloads['input-contract.json'] = (json.dumps(contract, indent=2)+'\n').encode()
    # Retain the qualified transport's legacy filename; only this tiny capsule
    # entry selects the indexer builder. No SSM numerical source is included.
    payloads['build-ssm.py'] = b'''# SPDX-License-Identifier: MIT
import importlib.util
from pathlib import Path
root=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('word_build',root/'tools/qualification/indexer-word-build.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m);m.build(root)
'''
    inventory = {n:dict(bytes=len(b), sha256=sha(b)) for n, b in sorted(payloads.items())}
    payloads['source-inputs.json'] = (json.dumps(inventory, indent=2)+'\n').encode()
    inventory = {n:dict(bytes=len(b), sha256=sha(b)) for n, b in sorted(payloads.items())}
    package = H/'package';package.mkdir(exist_ok=False)
    for name, raw in payloads.items():
        p = package/'inputs'/name;p.parent.mkdir(parents=True, exist_ok=True);p.write_bytes(raw)
    (package/'workspace-inputs.json').write_text(json.dumps(inventory, indent=2)+'\n')
    with (package/'workspace.tar.gz').open('xb') as out:
        with gzip.GzipFile(fileobj=out, mode='wb', filename='', mtime=0) as zipped:
            with tarfile.open(fileobj=zipped, mode='w', format=tarfile.PAX_FORMAT) as t:
                for name, raw in sorted(payloads.items()):
                    info = tarfile.TarInfo(name);info.size = len(raw);info.mode = 0o644
                    t.addfile(info, io.BytesIO(raw))
    plan = copy.deepcopy(read(OLD/'masked-build-plan.json'))
    plan.update(schema='synapse-lie.indexer-word-build.v1', label=LABEL,
        test_fixture_only_not_admission=True, authorization='Local method fixture only; not GPU/build admission')
    spec = importlib.util.spec_from_file_location('keeper', H/'build-controller.py')
    keeper = importlib.util.module_from_spec(spec);spec.loader.exec_module(keeper)
    for name in keeper.STAGED:
        p = package/name if name.startswith('workspace') else H/name
        plan['local_inputs'][name] = str(p.relative_to(R))
        plan['staged_sizes'][name] = p.stat().st_size;plan['staged_sha256'][name] = sha(p.read_bytes())
    plan['runner_source_sha256'] = sha((H/'build-controller.py').read_bytes())
    keeper.validate(plan)
    (H/'validation-fixture.json').write_text(json.dumps(plan, indent=2)+'\n')
    result = dict(passed=True, files=len(inventory), bytes=sum(p['bytes'] for p in inventory.values()),
        archive_sha256=sha((package/'workspace.tar.gz').read_bytes()),
        manifest_sha256=sha((package/'workspace-inputs.json').read_bytes()),
        exact_lifecycle_helpers=len(bodies), native_control_image_imported_exact=True,
        native_control_recompiled=False, actual_HIP_compiled=False, actual_CTest_executed=False,
        GPU_used=False, remote_stage=False, future_grant=False)
    (H/'preparation.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':main()
