# SPDX-License-Identifier: MIT
"""Review a frozen synthetic counter run; never infer model or timing quality."""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

SCHEMA = 'synapse-lie.attention-mask-union-qualification.v1'
SYMBOL = ('_Z31LieAttentionMaskUnionDiagnosticPKjP31lie_diag_attention_union_counts'
          '29lie_diag_attention_union_plan')
ARGV = ['./lie-attention-union-qualify', '--qualify', '.']
REQUIRED_STAGE = {'lie-attention-union-qualify', 'expected-parent.hsaco',
                  'review-attention-mask-union.py', 'review-attention-mask-union-run.py'}


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def plain(root, name, limit, minimum=1):
    assert isinstance(name, str) and re.fullmatch(r'[A-Za-z0-9_.-]{1,100}', name)
    assert name not in ('.', '..')
    path = root / name
    assert not path.is_symlink() and path.is_file(), name
    assert minimum <= path.stat().st_size <= limit, name
    return path


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        assert key not in result, 'Duplicate JSON field: ' + key
        result[key] = value
    return result


def decode(raw):
    def reject_constant(value):
        raise ValueError('Non-JSON constant: ' + value)
    return json.loads(raw, object_pairs_hook=unique_object, parse_constant=reject_constant)


def json_file(root, name):
    return decode(plain(root, name, 1024**2).read_bytes())


def integer(value, minimum, maximum):
    assert type(value) is int and minimum <= value <= maximum
    return value


def exact_record(actual, expected):
    assert type(actual) is dict and actual.keys() == expected.keys()
    assert actual == expected
    # Python considers True == 1; machine protocol types must still be exact.
    assert all(type(actual[key]) is type(value) for key, value in expected.items())


def loaded_image(root, plan):
    pins = plan['loaded_images']
    assert type(pins) is dict and set(pins) == {'parent'}
    pin = pins['parent']
    assert type(pin) is dict and set(pin) == {'sha256', 'bytes'}
    integer(pin['bytes'], 64, 16*1024**2)
    assert re.fullmatch(r'[0-9a-f]{64}', pin['sha256'])
    expected = plain(root, 'expected-parent.hsaco', 16*1024**2).read_bytes()
    assert expected[:4] == b'\x7fELF' and len(expected) == pin['bytes']
    assert hashlib.sha256(expected).hexdigest() == pin['sha256']
    assert plan['staged_sha256']['expected-parent.hsaco'] == pin['sha256']
    storage_path = plain(root, 'loaded-parent-storage.hsaco', 64*1024**2)
    storage = storage_path.read_bytes()
    assert len(storage) >= len(expected) and storage[:len(expected)] == expected
    report = json_file(root, 'loaded-codeobjects.json')
    assert set(report) == {'passed', 'memory_objects_observed', 'targets'}
    assert report['passed'] is True
    integer(report['memory_objects_observed'], 1, 100000)
    assert type(report['targets']) is list and len(report['targets']) == 1
    exact_record(report['targets'][0], dict(name='parent', expected_prefix_bytes=len(expected),
                                         loaded_storage_bytes=len(storage)))
    return dict(loaded_image_sha256=pin['sha256'],
                loaded_storage_sha256=digest(storage_path),
                expected_prefix_bytes=len(expected), loaded_storage_bytes=len(storage))


def graph_record(value, spec):
    assert type(value) is dict and set(value) == {
        'graph', 'nodes', 'edges', 'symbol', 'grid', 'block', 'dynamic_lds',
        'mask', 'output', 'plan'}
    groups = (spec['rows']+3)//4
    assert value['graph'] == 'changed-input' and value['symbol'] == SYMBOL
    integer(value['nodes'], 1, 1)
    integer(value['edges'], 0, 0)
    integer(value['dynamic_lds'], 0, 0)
    expected = {'grid': [groups, 1, 1], 'block': [32, 1, 1],
                'plan': [spec['rows'], spec['start_pos'], spec['mask_words'], groups, groups*7*4]}
    for key, wanted in expected.items():
        assert type(value[key]) is list and value[key] == wanted
        assert all(type(x) is int for x in value[key])
    mask = integer(value['mask'], 1, 2**64-1)
    output = integer(value['output'], 1, 2**64-1)
    assert mask % 4 == output % 4 == 0
    mask_end = mask + spec['rows']*spec['mask_words']*4
    output_end = output + groups*7*4
    assert mask_end <= 2**64 and output_end <= 2**64
    assert mask_end <= output or output_end <= mask, 'Aliased graph loans'
    return dict(symbol=SYMBOL, nodes=1, edges=0, grid=expected['grid'],
                block=expected['block'], captured_arguments=3,
                complete_by_value_plan=True, buffer_ranges_disjoint=True)


def output_records(root, specs):
    path = plain(root, 'fixture.stdout.jsonl', 1024**2)
    raw = path.read_bytes()
    assert raw.endswith(b'\n'), 'Incomplete fixture output'
    lines = raw.splitlines()
    assert len(lines) == 37, 'Incomplete/extra fixture event inventory'
    events = [decode(line) for line in lines]
    graph = graph_record(events[32], specs[32])
    records = events[:32] + events[33:36]
    for value, spec in zip(records, specs, strict=True):
        exact_record(value, dict(record=spec['index'], rows=spec['rows'], start=spec['start_pos'],
                                mask_words=spec['mask_words'], counts=((spec['rows']+3)//4)*7,
                                immutable=True, guards=True))
    exact_record(events[-1], dict(complete=True, records=35, graph_replays=3, cleanup=True,
                                 archive_closed=True, loaded_image=True,
                                 model_inference=False, performance_assessed=False))
    assert plain(root, 'fixture.stderr.log', 1024**2, minimum=0).read_bytes() == b'', \
        'Unexpected fixture diagnostics'
    return graph


def check(root, expected):
    root = Path(root)
    assert isinstance(expected, str) and re.fullmatch(r'[0-9a-f]{64}', expected)
    plan_path = plain(root, 'plan.json', 1024**2)
    assert digest(plan_path) == expected, 'Frozen plan SHA256 differs'
    plan = decode(plan_path.read_bytes())
    assert plan['schema'] == SCHEMA and plan['cases'] == ['fixture']
    assert plan['fixture_argv'] == ARGV
    pins = plan['staged_sha256']
    assert type(pins) is dict and REQUIRED_STAGE <= pins.keys() and len(pins) <= 32
    for name, want in pins.items():
        assert isinstance(want, str) and re.fullmatch(r'[0-9a-f]{64}', want)
        assert digest(plain(root, name, 64*1024**2)) == want, name
    exit_record = json_file(root, 'fixture-exit.json')
    exact_record(exit_record, dict(actual_exit_code=0, timed_out=False, argv=ARGV))
    images = loaded_image(root, plan)
    module_spec = importlib.util.spec_from_file_location(
        'lie_attention_union_complete_archive', root/'review-attention-mask-union.py')
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    graph = output_records(root, module.cases())
    archive_path = plain(root, 'arrays.bin', module.MAX_ARCHIVE_BYTES)
    arrays = module.check_archive(archive_path)
    assert arrays['passed'] is True and arrays['complete_array_records'] == 35
    return dict(arrays, **images, graph=graph,
                plan_sha256=expected, archive_sha256=digest(archive_path),
                actual_GPU_launch_proven=True, model_inference=False,
                model_overlap_assessed=False, quality_assessed=False,
                performance_assessed=False, cleanup_verified=True)


if __name__ == '__main__':
    root, expected = Path(sys.argv[1]), sys.argv[2]
    result = dict(passed=False, actual_GPU_launch_proven=False, model_inference=False,
                  model_overlap_assessed=False, quality_assessed=False, performance_assessed=False)
    try:
        result.update(check(root, expected))
    except Exception as exc:
        result['error'] = repr(exc)
    with (root/'independent-review.json').open('x') as stream:
        json.dump(result, stream, indent=2)
        stream.write('\n')
    print(json.dumps(result))
    raise SystemExit(0 if result['passed'] else 1)
