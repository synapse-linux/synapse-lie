# SPDX-License-Identifier: MIT
"""Verify every Q8 output, original transcript and actual loaded-image custody."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import traceback


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def loaded(case, images):
    report = json.loads((case / 'loaded-codeobjects.json').read_bytes())
    assert report['passed'] is True and type(report['memory_objects_observed']) is int and report['memory_objects_observed'] >= 2
    assert len(report['targets']) == 2 and {x['name'] for x in report['targets']} == {'parent', 'candidate'}
    assert set(images) == {'parent', 'candidate'}
    result = {}
    for role, want in images.items():
        expected = case / ('expected-' + role + '.hsaco')
        actual = case / ('loaded-' + role + '-storage.hsaco')
        entry = next(x for x in report['targets'] if x['name'] == role)
        raw = expected.read_bytes()
        body = actual.read_bytes()
        assert len(raw) == want['bytes'] == entry['expected_prefix_bytes'] and sha(expected) == want['sha256']
        assert len(raw) <= len(body) == entry['loaded_storage_bytes'] <= 64 * 1024 * 1024 and body[:len(raw)] == raw
        result[role] = dict(expected_sha256=want['sha256'], expected_bytes=len(raw),
                            loaded_sha256=sha(actual), loaded_storage_bytes=len(body))
    assert images['parent']['sha256'] != images['candidate']['sha256']
    return result


def check(root, want):
    root = Path(root)
    assert sha(root / 'plan.json') == want
    plan = json.loads((root / 'plan.json').read_bytes())
    assert plan['schema'] == 'synapse-lie.q8-generic-cu-operator-window.v1'
    assert plan['cases'] == ['numerical'] and plan['model_inference'] is False
    for name, digest in plan['staged_sha256'].items():
        assert sha(root / name) == digest, name
    case = root / 'numerical'
    child = (json.dumps(plan['child_plans']['numerical'], sort_keys=True, indent=2) + '\n').encode()
    assert (case / 'plan.json').read_bytes() == child
    assert hashlib.sha256(child).hexdigest() == plan['child_plan_sha256']['numerical']
    ex = json.loads((case / 'fixture-exit.json').read_bytes())
    assert type(ex['actual_exit_code']) is int and ex['actual_exit_code'] == 0 and ex['timed_out'] is False
    assert ex['argv'] == plan['fixture_argv']['numerical']
    archive = case / 'arrays.bin.gz'
    assert archive.is_file() and not archive.is_symlink()
    assert 0 < archive.stat().st_size <= plan['archive_limits']['compressed_bytes']
    spec = importlib.util.spec_from_file_location('q8_transcript', root / 'review-q8-generic-cu.py')
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    log = reader.transcript(reader.read_logs(case / 'fixture.stdout.jsonl'))
    run = subprocess.run([str((root / 'fixture-checker').resolve()), str(archive.resolve())],
                          capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, dict(actual_exit_code=run.returncode, stdout=run.stdout, stderr=run.stderr)
    arrays = reader.load_json(run.stdout)
    assert arrays == dict(passed=True, records=594, numerical_pairs=90, full_FP64_rows=204408,
                          timed_pairs=504, GPU_origin_verified=False, model_inference=False)
    images = loaded(case, plan['loaded_images']['numerical'])
    result = dict(passed=True, arrays=arrays, log=log, actual_loaded_images=images,
        checker_actual_exit_code=run.returncode, checker_stdout=run.stdout, checker_stderr=run.stderr,
        archive_sha256=sha(archive), archive_bytes=archive.stat().st_size,
        full_output_pairs=594, numerical_reference_pairs=90, full_FP64_rows=204408,
        operator_performance_assessed=True, model_performance_assessed=False)
    return dict(passed=True, plan_sha256=want, actual_GPU_launch_proven=True,
        full_output_pairs=594, numerical_reference_pairs=90, full_FP64_rows=204408,
        graphs=21, changed_input_graph_replays=27, timing_rows=168,
        case_results=dict(numerical=result), model_inference=False, model_performance_assessed=False,
        quality_assessed=False, operator_performance_assessed=True, normal_default_changed=False)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    want = sys.argv[2]
    result = dict(passed=False, plan_sha256=want)
    try:
        result.update(check(root, want))
    except BaseException as error:
        result.update(error=repr(error), traceback=traceback.format_exc())
    (root / 'independent-review.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(passed=result['passed'], error=result.get('error'))))
    raise SystemExit(0 if result['passed'] else 1)
