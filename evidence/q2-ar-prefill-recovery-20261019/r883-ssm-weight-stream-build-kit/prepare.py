# SPDX-License-Identifier: MIT
"""Prepare an unfrozen masked build kit; no target access or build execution."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R, E = H.parents[2], H.parent
OLD = E / 'r874-q8-weight-hint-normal-build'
CAPSULE = E / 'r881-ssm-weight-stream-source-capsule'
LABEL = 'lie-ssm-weight-stream-build-20261108-r883'
SCHEMA = 'synapse-lie.ssm-weight-stream-build.v1'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def functions(source):
    return {n.name: hashlib.sha256(''.join(source.splitlines(True)[n.lineno-1:n.end_lineno]).encode()).hexdigest()
            for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)}


def main():
    assert not (H / 'preparation.json').exists(), 'Do not overwrite a prepared scope'
    capsule = read(CAPSULE / 'verification.json')
    assert capsule['source_capsule_verified'] is True
    for name, field in [('workspace.tar.gz', 'archive_sha256'), ('workspace-inputs.json', 'manifest_sha256')]:
        assert sha(CAPSULE / 'package' / name) == capsule[field]
    method = read(E / 'r882-ssm-weight-stream-independent-review/method-qualification.json')
    assert method['passed'] is True and method['actual_complete_build_review_executed'] is False
    for name, pin in method['source_sha256'].items():
        assert sha(R / name) == pin
    old_label = 'lie-q8-weight-hint-normal-build-20261107-r874'
    old_schema = 'synapse-lie.q8-weight-hint-normal-build.v1'
    copied = ('build-controller.py', 'launch-build.py', 'drive-build.py', 'collect-build.py',
              'external-build-check.py', 'safe-extraction.py', 'test-build-method.py')
    exact_bodies = {}
    for name in copied:
        source = (OLD / name).read_text()
        changed = source
        if name in ('build-controller.py', 'external-build-check.py'):
            assert changed.count(old_label) == 1
            changed = changed.replace(old_label, LABEL, 1)
        if name == 'build-controller.py':
            assert changed.count(old_schema) == 1
            changed = changed.replace(old_schema, SCHEMA, 1)
        # The only changed function is validate's schema constant. No process,
        # KFD, thermal, stage, collection or retirement body is changed.
        before, after = functions(source), functions(changed)
        for key in before:
            if name == 'build-controller.py' and key == 'validate':
                continue
            assert before[key] == after[key], (name, key)
        exact_bodies[name] = {k: v for k, v in before.items()
                             if not (name == 'build-controller.py' and k == 'validate')}
        (H / name).write_text(changed)
    (H / 'owned-build-helpers.py').write_bytes((OLD / 'owned-build-helpers.py').read_bytes())
    (H / 'build-case.py').write_bytes((E / 'r812-ssm-epilogue-vector-build/build-case.py').read_bytes())
    tree = ast.parse((H / 'build-controller.py').read_text())
    literal = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                   and any(isinstance(v, ast.Name) and v.id == 'HELPER_SOURCE' for v in n.targets))
    assert literal == (H / 'owned-build-helpers.py').read_text()
    helper_bodies = functions(literal)
    assert len(helper_bodies) == 18
    preservation = dict(exact_function_bodies=helper_bodies, exact_transport_functions=exact_bodies,
        preserved_from=str(OLD.relative_to(R)), actual_lifecycle_changes=False,
        build_case_exact_from='r812-ssm-epilogue-vector-build', installed_SDK_file_count=141)
    (H / 'helper-preservation.json').write_text(json.dumps(preservation, indent=2) + '\n')
    canonical = R / 'tools/qualification/ssm-weight-stream-review.py'
    source = canonical.read_text(); nodes = ast.parse(source).body
    guard = nodes[-1]
    assert isinstance(guard, ast.If) and "__name__ == '__main__'" in ast.get_source_segment(source, guard.test)
    prefix = ''.join(source.splitlines(True)[:guard.lineno-1])
    footer = '''
if __name__ == '__main__':
    import traceback
    stage = Path(sys.argv[1])
    try:
        result = review(stage / 'workspace', stage / 'workspace-inputs.json',
                        stage / 'build-case-result.json', stage / 'independent-build-review')
        code = 0
    except BaseException as error:
        result = dict(passed=False, error=repr(error), traceback=traceback.format_exc(),
            GPU_used=False, model_inference=False, future_grant=False)
        code = 1
    result['plan_sha256'] = sha(stage / 'plan.json')
    (stage / 'independent-review.json').write_text(json.dumps(result, indent=2) + '\\n')
    print(json.dumps(result), flush=True)
    raise SystemExit(code)
'''
    generated = prefix + footer
    assert functions(generated) == functions(source)
    (H / 'build-review.py').write_text(generated)
    spec = importlib.util.spec_from_file_location('ssm_weight_keeper', H / 'build-controller.py')
    keeper = importlib.util.module_from_spec(spec);spec.loader.exec_module(keeper)
    fixture = copy.deepcopy(read(OLD / 'validation-fixture.json'))
    fixture.update(label=LABEL, schema=SCHEMA, test_fixture_only_not_admission=True,
        authorization='Local method fixture only. Actual Mini and normal Q8 retirement, '
            'fresh predecessor and live target gates are still required; not GPU admission.',
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True, cwd=R).strip(),
        source_has_frozen_uncommitted_qualification_updates=False,
        local_source_inventory_sha256=capsule['manifest_sha256'])
    fixture.pop('predecessor', None)
    for name in keeper.STAGED:
        path = CAPSULE / 'package' / name if name.startswith('workspace') else H / name
        fixture['local_inputs'][name] = str(path.relative_to(R))
        fixture['staged_sha256'][name] = sha(path)
        fixture['staged_sizes'][name] = path.stat().st_size
    fixture['runner_source_sha256'] = sha(H / 'build-controller.py')
    keeper.validate(fixture)
    (H / 'validation-fixture.json').write_text(json.dumps(fixture, indent=2) + '\n')
    result = dict(passed=True, scope_frozen=False, admitted=False, actual_remote_access=False,
        actual_build=False, actual_GPU_used=False, original_model_payload_read_or_hashed=False,
        exact_lifecycle_helpers=18, SDK_file_pins=141, no_duplicate_source_archive=True,
        native_capsule_archive_sha256=capsule['archive_sha256'],
        native_capsule_inventory_sha256=capsule['manifest_sha256'],
        canonical_review_sha256=sha(canonical), review_function_bodies_identical=True,
        source_sha256={name: sha(H / name) for name in (*copied, 'prepare.py', 'build-case.py',
                      'build-review.py', 'owned-build-helpers.py', 'helper-preservation.json', 'validation-fixture.json')},
        normal_default_changed=False, future_grant=False)
    (H / 'preparation.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
