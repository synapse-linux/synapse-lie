# SPDX-License-Identifier: MIT
"""Reuse qualified owned build/retirement transport; no remote contact/admission."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
E = H.parent
OLD = E/'r812-ssm-epilogue-vector-build'
PREP = E/'r846-hc-down-panel-pair-build-preparation'
LABEL = 'lie-hc-down-panel-pair-build-20261107-r854'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main():
    assert not (H/'method-preparation.json').exists(), 'No implicit method overwrite'
    # Reuse the HC-specific review finalized after the original method export.
    with (H/'build-review.py').open('xb') as stream:
        stream.write((E/'r847-hc-down-panel-pair-build/build-review.py').read_bytes())
    proof = read(PREP/'preparation.json')
    package = read(PREP/'package-verification.json')
    assert proof['passed'] and package['passed']
    assert sha(PREP/'package/workspace.tar.gz') == package['archive_sha256']
    assert sha(PREP/'package/workspace-inputs.json') == package['manifest_sha256']
    for name, record in read(PREP/'package/workspace-inputs.json').items():
        if name.startswith(('tools/','include/','src/','kernels/')) or name == 'LICENSE':
            assert sha(ROOT/name) == record['sha256'], name
    previous = 'lie-ssm-epilogue-vector-build-20261106-r812'
    schema = 'synapse-lie.hc-down-panel-pair-build.v1'
    for name in ['build-controller.py','launch-build.py','drive-build.py',
                 'collect-build.py','external-build-check.py','safe-extraction.py','test-build-method.py']:
        text = (OLD/name).read_text()
        if name in ['build-controller.py','external-build-check.py']:
            assert text.count(previous) == 1
            text = text.replace(previous,LABEL)
        if name == 'build-controller.py':
            assert text.count('synapse-lie.ssm-epilogue-vector-build.v1') == 1
            text = text.replace('synapse-lie.ssm-epilogue-vector-build.v1',schema)
        with (H/name).open('x') as stream: stream.write(text)
    case = (OLD/'build-case.py').read_text()
    assert case.count("workspace/build-ssm.py") == 1
    with (H/'build-case.py').open('x') as stream:
        stream.write(case.replace('workspace/build-ssm.py','workspace/build-hc-panel.py'))
    tree = ast.parse((H/'build-controller.py').read_text())
    source = [node.value.value for node in tree.body if isinstance(node,ast.Assign)
              and any(isinstance(target,ast.Name) and target.id == 'HELPER_SOURCE' for target in node.targets)]
    assert len(source) == 1
    with (H/'owned-build-helpers.py').open('x') as stream: stream.write(source[0])
    assert sha(H/'owned-build-helpers.py') == sha(OLD/'owned-build-helpers.py')
    old_preserved = read(OLD/'helper-preservation.json')
    bodies = {}
    for node in ast.parse(source[0]).body:
        if isinstance(node,ast.FunctionDef):
            body = ''.join(source[0].splitlines(keepends=True)[node.lineno-1:node.end_lineno])
            bodies[node.name] = hashlib.sha256(body.encode()).hexdigest()
    assert bodies == old_preserved['exact_function_bodies']
    (H/'helper-preservation.json').write_text(json.dumps(dict(
        exact_function_bodies=bodies, preserved_from=str(OLD.relative_to(ROOT)),
        actual_lifecycle_changes=False, workspace_build_entry_path_only_changed=True),indent=2)+'\n')
    spec = importlib.util.spec_from_file_location('hc_masked_keeper', H/'build-controller.py')
    keeper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(keeper)
    plan = copy.deepcopy(read(OLD/'masked-build-plan.json'))
    plan.update(schema=schema,label=LABEL,test_fixture_only_not_admission=True,
                authorization='CPU-only method fixture; not GPU/build admission')
    for name in keeper.STAGED:
        path = PREP/'package'/name if name.startswith('workspace') else H/name
        assert path.is_file(),str(path)
        plan['local_inputs'][name] = str(path.relative_to(ROOT))
        plan['staged_sha256'][name] = sha(path)
        plan['staged_sizes'][name] = path.stat().st_size
    plan['runner_source_sha256'] = sha(H/'build-controller.py')
    keeper.validate(plan)
    (H/'validation-fixture.json').write_text(json.dumps(plan,indent=2)+'\n')
    record = dict(passed=True, CPU_only=True, remote_contact=False,
        lifecycle_helpers_exact=len(bodies), source_package_sha256=package['archive_sha256'],
        intended_HIP_translation_units=1, intended_actual_CPU_CTests=6,
        frozen_runtime_plan=False, GPU_used=False, future_grant=False)
    (H/'method-preparation.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record))


if __name__ == '__main__':
    main()
