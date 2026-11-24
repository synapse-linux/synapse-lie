# SPDX-License-Identifier: MIT
"""Frozen real-model mask diagnostic: command, route, full archive and image gates."""
import collections
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import traceback

SCHEMA = 'synapse-lie.attention-mask-observer-model256k.v1'
CASES = ['control', 'observer']
DEPTHS = list(range(2048, 262145, 2048))


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


A = module('frozen_model_mask_archive', Path(__file__).with_name('review-attention-mask-observer.py'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def expected_environment(root, index, p):
    stem = str(index)+'-'+CASES[index]
    env = dict(p['fixed_environment'], LC_ALL='C', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
        LIE_QWEN_GDN_WINDOW8='0', LIE_BENCH_FORCE_SNAPSHOT='1',
        LIE_QWEN_PREFILL_SSM_SCHEDULE='0', LIE_QWEN_PREFILL_SSM_TILE128='0',
        LIE_DIAG_IQ2_NARROW_COMMIT='0', LIE_DIAG_CODEOBJECT_DIRECTORY=str(root/(stem+'-images')))
    if index == 1:
        env['LIE_DIAG_ATTN_MASK_DIRECTORY'] = str(root/'model-masks')
    return env


def expected_argv(root, index, p):
    stem = str(index)+'-'+CASES[index]
    return [str(root/('qwen-control' if index == 0 else 'qwen-observer')),
        '--model', p['model_path'], '--output', str(root/(stem+'.jsonl')),
        '--rope-scaling', 'yarn2', '--prefill-chunk', '2048', '--users', '1',
        '--warmups', '0', '--ignore-eos', '--kv-live-session-cache', 'off',
        '--suite', 'corpus-walk-core', '--tokens-file', str(root/'tokens.json'),
        '--ctx-alloc', '262273', '--ctx-start', '2048', '--ctx-max', '262144',
        '--step-incr', '2048', '--gen-tokens', '1', '--repetitions', '1',
        '--kv-cache-ram-mb', '0', '--restore', 'auto']


def check_command(root, index, p):
    stem = str(index)+'-'+CASES[index]
    command = json.loads((root/(stem+'-command.json')).read_text())
    assert command == dict(argv=expected_argv(root, index, p),
        env_delta=expected_environment(root, index, p), observer_enabled=index == 1,
        performance_assessed=False, quality_assessed=False, MTP_optimization_paused=True)
    result = json.loads((root/(stem+'-exit.json')).read_text())
    assert result['actual_exit_code'] == result['model_exit_code'] == 0
    assert result['model_timed_out'] is False and result['error'] is None


def check_walk(root, index, p):
    stem = str(index)+'-'+CASES[index]
    tokens = json.loads((root/'tokens.json').read_text())
    witness = json.loads((root/'reference-frontiers.json').read_text())
    assert [v['context'] for v in witness['points']] == DEPTHS
    inputs, jobs, samples, points, routes = [], [], [], [], []
    counts = collections.Counter()
    last = None
    with (root/(stem+'.jsonl')).open() as stream:
        for line in stream:
            value = json.loads(line)
            counts[value['event']] += 1
            if last is None:
                assert value == p['expected_identity']
            last = value
            if value['event'] == 'input':
                n = DEPTHS[len(inputs)]
                assert value['physical_ids'] == tokens[:n]
                inputs.append(hashlib.sha256(json.dumps(value['physical_ids'], separators=(',', ':')).encode()).hexdigest())
            elif value['event'] == 'job':
                jobs.append(value)
            elif value['event'] == 'sample':
                samples.append(value)
            elif value['event'] == 'walk_point':
                points.append(value)
            elif value['event'] == 'kernel_dispatch':
                routes.append(value)
    assert last == dict(event='complete', exit_code=0)
    assert dict(counts) == p['expected_event_counts']
    assert len(inputs) == len(jobs) == len(samples) == len(points) == 128
    assert len(routes) == 1 and routes[0]['kernel_plan']['host_dispatch_observed'] is True
    output = []
    for i, (n, job, point, sample) in enumerate(zip(DEPTHS, jobs, points, samples)):
        assert job['prompt_tokens'] == point['prompt_tokens'] == n
        assert job['prefill_tokens'] == point['prefill_tokens'] == 2048
        assert job['cached_tokens'] == point['cached_tokens'] == n-2048
        assert job['output_tokens'] == point['output_tokens'] == 1
        assert job['output_ids'] == witness['points'][i]['native_output_ids'][:1]
        assert len(job['output_ids']) == 1 and type(job['output_ids'][0]) is int
        assert 0 <= job['output_ids'][0] < 248320 and job['finish'] == 'length'
        assert job['prefill_calls'] == job['decode_calls'] == 1
        assert job['prefill_scope'] == 'prepared_phase_elapsed' and point['prefill_scope'] == 'core_sync_elapsed'
        assert not any(job[k] for k in ['mtp_drafted_tokens', 'mtp_accepted_tokens',
            'checkpoint_replayed_tokens', 'live_cached_tokens', 'ssd_cached_tokens'])
        assert not point['replayed_tokens'] and point['restore_method'] == ('none' if i == 0 else 'snapshot')
        for label in ['prefill', 'decode', 'checkpoint_capture', 'checkpoint_restore']:
            key = label+'_ns'
            assert job['checkpoint_'+key if label in ['prefill', 'decode'] else key] == point[key]
            assert type(point[key]) is int and point[key] >= 0
        assert point['prefill_ns'] > 0 and point['decode_ns'] > 0
        assert type(job['total_ns']) is int and job['total_ns'] >= point['prefill_ns']+point['decode_ns']
        assert job['checkpoint_payload_bytes'] == point['snapshot_payload_bytes']
        if n == 262144:
            assert job['checkpoint_capture_ns'] == job['checkpoint_payload_bytes'] == 0
        else:
            assert job['checkpoint_capture_ns'] > 0 and job['checkpoint_payload_bytes'] > 0
        assert (job['checkpoint_restore_ns'] == 0) == (i == 0)
        prep = sample['preparation']
        assert prep['available'] is True and prep['timing_valid'] is True
        assert all(prep[k] == 0 for k in ['tickets', 'io_outstanding', 'reader_output_bytes', 'io_failures'])
        assert prep['reader_owned_bytes'] == 5703936
        assert all(type(prep[k]) is int and prep[k] >= 0 for k in ['reader_owned_bytes', 'read_calls', 'read_bytes', 'cache_hits'])
        output.append(dict(context=n, native_output_ids=job['output_ids'], physical_input_sha256=inputs[i],
                           raw_prefill_ns=point['prefill_ns'], raw_decode_ns=point['decode_ns']))
    return dict(points=output, host_dispatch=routes[0], performance_assessed=False)


def check_images(root, directory, sources, p):
    loaded = json.loads((directory/'loaded-codeobjects.json').read_text())
    assert loaded['passed'] is True and type(loaded['memory_objects_observed']) is int
    assert loaded['memory_objects_observed'] > 0
    assert [v['name'] for v in loaded['targets']] == ['parent', 'candidate']
    result = {}
    for role, name in sources.items():
        expected = (root/name).read_bytes()
        assert sha(root/name) == p['staged_sha256'][name]
        assert (directory/('expected-'+role+'.hsaco')).read_bytes() == expected
        actual = directory/('loaded-'+role+'-storage.hsaco')
        assert actual.is_file() and not actual.is_symlink()
        raw = actual.read_bytes()
        assert len(expected) <= len(raw) <= 64*1024**2 and raw[:len(expected)] == expected
        target = next(v for v in loaded['targets'] if v['name'] == role)
        assert target['expected_prefix_bytes'] == len(expected) and target['loaded_storage_bytes'] == len(raw)
        result[role] = dict(image_sha256=sha(root/name), loaded_storage_sha256=sha(actual),
                           expected_prefix_bytes=len(expected), loaded_storage_bytes=len(raw))
    return result


def check(root, want):
    if not __debug__:
        raise RuntimeError('Qualification requires Python assertions enabled')
    assert sha(root/'plan.json') == want
    p = json.loads((root/'plan.json').read_text())
    assert p['schema'] == SCHEMA and p['cases'] == CASES
    assert p['model_inference'] is True and p['performance_assessed'] is False
    assert p['quality_assessed'] is False and p['production_default_changed'] is False
    assert p['mask_config'] == A.PRODUCTION and p['raw_archive_bytes'] == 1612881280
    for name, digest in p['staged_sha256'].items():
        assert (root/name).is_file() and not (root/name).is_symlink()
        assert sha(root/name) == digest and (root/name).stat().st_size == p['staged_sizes'][name], name
    binding = json.loads((root/'binding.json').read_text())
    assert binding['passed'] is True and binding['unchanged_numerical_GPU_images'] == 35
    assert binding['total_private_GPU_images'] == 36 and binding['numerical_algorithms_changed'] is False
    assert binding['private_binary']['sha256'] == p['staged_sha256']['qwen-observer']
    assert binding['normal_reference']['captured']['sha256'] == p['staged_sha256']['qwen-control']
    assert binding['additional_exact_counter_image'] == p['staged_sha256']['expected-counter.hsaco']
    runs, images = [], []
    for index in range(2):
        check_command(root, index, p)
        runs.append(check_walk(root, index, p))
        stem = str(index)+'-'+CASES[index]
        records = []
        for line in (root/(stem+'.log')).open():
            assert not line.startswith(('LIE_ROW_BACKING_CREATE ', 'LIE_ROW_BACKING_REJECT '))
            if line.startswith('LIE_QWEN_ROW_STORAGE '):
                records.append({k:int(v) for k,v in (item.split('=') for item in line.split()[1:])})
        assert records == [dict(status=2, selected=0, reused=0, bytes=0, copy_ns=0,
                               verify_ns=0, scratch_bytes=0, reader_status=0, close_status=0)]
        storage = json.loads((root/(stem+'-storage.json')).read_text())
        assert storage == p['expected_source_storage']
        assert storage['source_stat'] == p['model_assets']['qwen']['stat'] and storage['passed'] is True
        assert storage['path'] == p['model_path'] and storage['unencoded_coverage_bytes'] == 102400491520
        images.append(check_images(root, root/(stem+'-images'),
                                   dict(parent='expected-indexer.hsaco', candidate='expected-indexer.hsaco'), p))
    assert runs[0]['host_dispatch'] == runs[1]['host_dispatch']
    assert [v['native_output_ids'] for v in runs[0]['points']] == [v['native_output_ids'] for v in runs[1]['points']]
    masks = A.check_archive(root/'model-masks/masks.bin', root/'model-masks/masks.meta.json')
    mask_images = check_images(root, root/'model-masks',
        dict(parent='expected-attention.hsaco', candidate='expected-counter.hsaco'), p)
    return dict(passed=True, plan_sha256=want, actual_original_model_frontiers=256,
        runs=runs, normal_indexer_images=images, mask_images=mask_images, mask_archive=masks,
        complete_array_records=48, complete_counts_checked=172032,
        actual_model_mask_overlap_assessed=True, original_model_route_and_output_preserved=True,
        complete_physical_prefixes_checked=True, loaded_attention_counter_images_verified=True,
        actual_GPU_launch_proven=True, model_inference=True, quality_assessed=False,
        production_default_changed=False, performance_assessed=False, model_timing_usable=False,
        MTP_optimization_paused=True)


if __name__ == '__main__':
    root, want = Path(sys.argv[1]), sys.argv[2]
    result = dict(passed=False, plan_sha256=want)
    try:
        result.update(check(root, want))
    except Exception as error:
        result.update(error=repr(error), traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ['runs', 'mask_archive']}))
    raise SystemExit(0 if result['passed'] else 1)
