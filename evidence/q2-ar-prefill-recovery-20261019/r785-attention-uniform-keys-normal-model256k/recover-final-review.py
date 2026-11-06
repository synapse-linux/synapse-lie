# SPDX-License-Identifier: MIT
"""CPU-only corrected review; never rewrite the failed frozen GPU receipts."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
OUT = H / 'review-recovery'
WANT = '7404d42fb4e72748f6110a397c73974ac27da1931331cbe5f06c1889b13de7a7'
OLD = "and p['candidate_is_normal_default']is False"
NEW = "and p['candidate_is_normal_default']is True"


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def corrected_source(source):
    assert source.count(OLD) == 1
    tree = ast.parse(source)
    seen = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and ast.unparse(node.left) == "p['candidate_is_normal_default']":
            assert len(node.ops) == len(node.comparators) == 1
            assert isinstance(node.ops[0], ast.Is)
            seen.append(node.comparators[0].value)
    assert sorted(seen) == [False, True], 'The documented contradictory checks are absent'
    replacement = source.replace(OLD, NEW)
    # Prove the entire AST change is exactly one Boolean constant. Keep every
    # numerical, output, scope, command, storage and loaded-image assertion.
    changed = 0
    for node in ast.walk(tree):
        if (isinstance(node, ast.Compare)
                and ast.unparse(node.left) == "p['candidate_is_normal_default']"
                and node.comparators[0].value is False):
            node.comparators[0].value = True
            changed += 1
    assert changed == 1
    assert ast.dump(tree, include_attributes=False) == ast.dump(ast.parse(replacement), include_attributes=False)
    return replacement


def main():
    assert not OUT.exists(), 'Do not overwrite an earlier CPU review'
    read = lambda path: json.loads(path.read_bytes())
    p = read(H / 'window-plan.json')
    assert sha(H / 'window-plan.json') == WANT
    r = H / p['label']
    logical = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run') / p['label']
    binaries = {name: ROOT / p['local_inputs'][name] for name in ('qwen-control', 'qwen-candidate')}
    verification = read(H / 'verification.json')
    strong, release, saved = (read(r / name) for name in
                              ('strong-closure.json', 'release.json', 'independent-review.json'))
    assert verification['artifact_hashes_verified'] == 148 and verification['external_passed'] is True
    assert verification['passed'] is False and verification['actual_launch_exit'] == 1
    assert sha(r / 'strong-closure.json') == verification['strong_sha256'] == release['strong_closure_sha256']
    assert sha(r / 'release.json') == verification['release_sha256']
    assert not strong['passed'] and not release['passed'] and not saved['passed']
    assert strong['independent_review_exit_code'] == 1 and strong['observer_error'] is None
    assert strong['commands'] == [dict(case=name, index=i, actual_exit_code=0) for i, name in enumerate(p['cases'])]
    assert saved['error'] == 'AssertionError()' and OLD in saved['traceback']
    assert p['candidate_is_normal_default'] is True

    def inventory():
        for name, digest in strong['artifact_hashes'].items():
            assert sha(binaries.get(name, r / name)) == digest, name

    class ReadOnlyMappedPath(type(Path())):
        def physical(self):
            value = Path(str(self))
            if value.is_relative_to(logical):
                relative = value.relative_to(logical)
                return binaries.get(str(relative), r / relative)
            return value

        def open(self, mode='r', *args, **kwargs):
            if mode not in ('r', 'rb', 'rt'):
                raise ValueError('Recovery inputs are read-only')
            return self.physical().open(mode, *args, **kwargs)

        def exists(self, *args, **kwargs):
            return self.physical().exists(*args, **kwargs)

        def rglob(self, pattern, *args, **kwargs):
            for file in self.physical().rglob(pattern, *args, **kwargs):
                yield ReadOnlyMappedPath(logical / file.relative_to(r))

    def reviewer(source, name):
        module = types.ModuleType(name)
        module.__file__ = str(r / 'review.py')
        exec(compile(source, module.__file__, 'exec'), module.__dict__)
        module.Path = module.W.Path = module.P.Path = ReadOnlyMappedPath
        return module

    inventory()
    original = (r / 'review.py').read_text()
    assert sha(r / 'review.py') == p['staged_sha256']['review.py']
    try:
        reviewer(original, 'retained_failed_review').check(ReadOnlyMappedPath(logical), WANT)
    except AssertionError:
        pass
    else:
        raise AssertionError('Original reviewer did not reproduce its failure')
    corrected = corrected_source(original)
    refusals = []
    for name, source in [('missing_condition', original.replace(OLD, '')),
                         ('duplicated_condition', original + '\n# ' + OLD),
                         ('already_changed', corrected)]:
        try:
            corrected_source(source)
        except AssertionError:
            refusals.append(name)
        else:
            raise AssertionError('Invalid correction accepted: ' + name)
    result = reviewer(corrected, 'corrected_CPU_review').check(ReadOnlyMappedPath(logical), WANT)
    assert result['passed'] and result['excluded_samples'] == 0
    assert result['measured_frontiers'] == 512 and result['predeclared_warmup_frontiers'] == 256
    # Independently recompute all signed rates/orders from integer durations.
    sys.path.insert(0, str(ROOT / 'tools/qualification'))
    from model_walk_rates import summarize
    rates = summarize(result['runs'], p['depths'])
    for actual, frozen in zip(rates['per_context'], result['points'], strict=True):
        assert actual['context'] == frozen['context']
        for phase in ('PP', 'AR'):
            for arm in ('control', 'candidate'):
                assert abs(actual[arm][phase] - frozen[arm][phase]) <= 1e-9
            assert abs(actual[phase + '_delta_percent'] - frozen[phase + '_delta_percent']) <= 1e-10
    policy_path = H.parent / 'r702-ssm-group8-model256k/publish-result.py'
    checks = read(policy_path.with_name('postprocessing-decision-checks.json'))
    assert checks['passed'] and checks['tested_source_sha256'] == sha(policy_path)
    spec = importlib.util.spec_from_file_location('retained_comparison_policy', policy_path)
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    decision = policy.decision(rates['aggregate'], rates['order_pair_delta_percent'])
    inventory()
    assert read(r / 'independent-review.json') == saved
    OUT.mkdir()
    (OUT / 'corrected-review.py').write_text(corrected)
    (OUT / 'corrected-independent-review.json').write_text(json.dumps(result, indent=2) + '\n')
    (OUT / 'rates.json').write_text(json.dumps(rates, indent=2) + '\n')
    proof = dict(passed=True, scope='separate corrected CPU review, not original frozen-review success',
                 plan_sha256=WANT, original_review_exit_code=1, original_driver_exit_code=1,
                 original_review_failure_reproduced=True, original_receipts_unchanged=True,
                 original_reviewer_sha256=sha(r / 'review.py'),
                 corrected_reviewer_sha256=sha(OUT / 'corrected-review.py'),
                 correction=dict(before=OLD, after=NEW, Boolean_AST_nodes_changed=1),
                 unchanged_walk_reviewer_sha256=sha(r / 'walk-review.py'),
                 unchanged_trace_reviewer_sha256=sha(r / 'profile-review.py'),
                 artifact_hashes_verified_before_and_after=len(strong['artifact_hashes']),
                 corrected_review_sha256=sha(OUT / 'corrected-independent-review.json'),
                 rates_sha256=sha(OUT / 'rates.json'), all128_rate_cells_independently_recomputed=True,
                 all768_full_output_streams_verified=True, refusals=refusals,
                 strong_sha256=verification['strong_sha256'], release_sha256=verification['release_sha256'],
                 external_retirement_passed=True, policy_source_sha256=sha(policy_path), decision=decision,
                 source_sha256=sha(Path(__file__)), GPU_used=False, no_GPU_rerun=True,
                 selected_normal_changed=False, quality_assessed=False, future_grant=False)
    (OUT / 'recovery-proof.json').write_text(json.dumps(proof, indent=2) + '\n')
    print(json.dumps(dict(passed=True, original_failure_preserved=True,
        aggregate=rates['aggregate'], orders=rates['order_pair_delta_percent'], decision=decision)), flush=True)


if __name__ == '__main__':
    main()
