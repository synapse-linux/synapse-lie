# SPDX-License-Identifier: MIT
"""Frozen exact three-arm image, numerical and complete-operator review."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def loaded_images(root, plan):
    exit_record = json.loads((root / 'fixture-exit.json').read_text())
    assert exit_record == dict(actual_exit_code=0, timed_out=False), 'failed or timed-out fixture'
    report = json.loads((root / 'loaded-codeobjects.json').read_text())
    assert report['passed'] is True and type(report['memory_objects_observed']) is int
    assert report['memory_objects_observed'] >= 3
    targets = report['targets']
    assert len(targets) == 3 and {row['name'] for row in targets} == {'parent', 'candidate', 'carry'}
    hashes = []
    for role in ('parent', 'candidate', 'carry'):
        expected = (root / ('expected-' + role + '.hsaco')).read_bytes()
        storage = (root / ('loaded-' + role + '-storage.hsaco')).read_bytes()
        pin = plan['loaded_images'][role]
        row = next(item for item in targets if item['name'] == role)
        assert hashlib.sha256(expected).hexdigest() == pin['sha256']
        assert len(expected) == pin['bytes'] == row['expected_prefix_bytes']
        assert len(storage) == row['loaded_storage_bytes'] and storage[:len(expected)] == expected
        hashes.append(pin['sha256'])
    assert len(set(hashes)) == 3, 'aliased three-arm images'
    return dict(actual_loaded_images_exact=True, distinct_loaded_images=3)


def check(root, expected):
    raw = (root / 'plan.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == expected, 'frozen plan hash'
    plan = json.loads(raw)
    assert plan['schema'] == 'synapse-lie.indexer-query-reuse4-component.v1'
    assert plan['cases'] == ['fixture']
    for name, digest in plan['staged_sha256'].items():
        assert sha(root / name) == digest, name
    images = loaded_images(root, plan)
    spec = importlib.util.spec_from_file_location('indexer_reuse4_review', root / 'review-indexer-query-reuse4.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return dict(module.check(root, expected), **images)


if __name__ == '__main__':
    root, expected = Path(sys.argv[1]), sys.argv[2]
    result = dict(passed=False, plan_sha256=expected, quality_assessed=False, performance_assessed=False)
    try:
        result.update(check(root, expected), passed=True, performance_assessed=True)
    except Exception as exc:
        result['error'] = repr(exc)
    with (root / 'independent-review.json').open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result))
    raise SystemExit(0 if result['passed'] else 1)
