# SPDX-License-Identifier: MIT
"""Refresh the unstarted SSM CPU kit against actual R891 and the walk reader."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess


H = Path(__file__).resolve().parent
R, E = H.parents[2], H.parent
OLD = E / 'r889-ssm-weight-stream-build-kit'
BUILD = E / 'r886-q8-weight-hint-normal-build-retry'
MINI = R / 'evidence/halo-q2-mini-nothink-mtp-20261108-r891'
CANONICAL = R / 'tools/qualification/q8-normal-delivery-retirement.py'
LABEL = 'lie-ssm-weight-stream-build-20261108-r892'
OLD_LABEL = 'lie-ssm-weight-stream-build-20261108-r889'
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def functions(text):
    return {node.name: ast.dump(node) for node in ast.parse(text).body if isinstance(node, ast.FunctionDef)}


def main():
    assert not (H / 'preparation.json').exists()
    old = read(OLD / 'qualification.json')
    assert old['passed'] and not old['scope_frozen'] and not old['admitted']
    for name, digest in old['source_sha256'].items():
        assert sha(OLD / name) == digest, name
    unchanged = ['build-controller.py', 'build-case.py', 'build-review.py',
        'owned-build-helpers.py', 'launch-build.py', 'drive-build.py', 'collect-build.py',
        'external-build-check.py', 'safe-extraction.py', 'test-build-method.py',
        'artifact.py', 'test-artifact.py']
    for name in unchanged:
        source = (OLD / name).read_text().replace(OLD_LABEL, LABEL)
        assert functions(source) == functions((OLD / name).read_text()), name
        (H / name).write_text(source)
    for name in ('helper-preservation.json',):
        (H / name).write_bytes((OLD / name).read_bytes())
    (H / 'predecessor.py').write_bytes(CANONICAL.read_bytes())
    assert sha(CANONICAL) == '09f0a97a55b71544de3233b37e19d4d9aae49e74e7e3f5b1959ba3d059c6367a'
    requested_sha = sha(MINI / 'window-plan.json')
    assert requested_sha == '305b487836e28e86d951b23e07f36ed8bdc3651b10f62774a13e38416c612b26'
    source = (OLD / 'mini-predecessor.py').read_text().replace('20261108-r890', '20261108-r891')
    source = source.replace("LABEL = 'halo-q2-mini-nothink-mtp-20261108-r891'",
                            "LABEL = 'halo-q2-mini-nothink-mtp-20261108-r891'\nPLAN_SHA256 = '" + requested_sha + "'")
    source = source.replace("    assert plan['label'] == expected_label", "    if expected_label == LABEL:\n        assert plan_sha == PLAN_SHA256\n    assert plan['label'] == expected_label", 1)
    source = source.replace('Requested R890 Mini', 'Requested R891 Mini')
    (H / 'mini-predecessor.py').write_text(source)
    for name in ('freeze-build.py', 'test-bridge.py', 'qualify.py'):
        text = (OLD / name).read_text().replace('20261108-r890', '20261108-r891').replace('R890', 'R891')
        (H / name).write_text(text)
    bound = load('normal_Q8_build_artifact', H / 'artifact.py').bind_collected(BUILD)
    (H / 'normal-build-binding.json').write_text(json.dumps(bound, indent=2) + '\n')
    p = copy.deepcopy(read(OLD / 'validation-fixture.json'))
    p.update(label=LABEL, source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=R, text=True).strip(),
             authorization='CPU-only kit refresh. No target access, stage or build until exact R891 requested Mini collection, final local receipt and independent retirement; completed R888 canonical evidence and fresh live gates also required. No automatic admission or future grant.')
    keeper = load('SSM_weight_keeper', H / 'build-controller.py')
    for name in keeper.STAGED:
        path = R / p['local_inputs'][name] if name.startswith('workspace') else H / name
        p['local_inputs'][name] = str(path.relative_to(R))
        p['staged_sha256'][name] = sha(path)
        p['staged_sizes'][name] = path.stat().st_size
    p['runner_source_sha256'] = sha(H / 'build-controller.py')
    keeper.validate(p)
    (H / 'validation-fixture.json').write_text(json.dumps(p, indent=2) + '\n')
    preparation = copy.deepcopy(read(OLD / 'preparation.json'))
    preparation.update(current_benchmark_must_retire_before_fresh_freeze=read(MINI / 'window-plan.json')['label'],
        requested_Mini_plan_sha256=requested_sha, corrected_canonical_reader_sha256=sha(CANONICAL),
        old_qualification_sha256=sha(OLD / 'qualification.json'),
        current_Mini_qualified=False, scope_frozen=False, admitted=False, target_access=False,
        actual_build=False, GPU_used=False, future_grant=False)
    preparation['source_sha256'] = {name: sha(H / name) for name in unchanged +
        ['prepare.py', 'predecessor.py', 'mini-predecessor.py', 'freeze-build.py',
         'validation-fixture.json', 'normal-build-binding.json']}
    (H / 'preparation.json').write_text(json.dumps(preparation, indent=2) + '\n')
    print(json.dumps(dict(passed=True, unchanged_lifecycle_functions=True,
        requested_Mini_plan_sha256=requested_sha, canonical_reader_sha256=sha(CANONICAL),
        scope_frozen=False, target_access=False, GPU_used=False, future_grant=False)), flush=True)


if __name__ == '__main__':
    main()
