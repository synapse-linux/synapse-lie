# SPDX-License-Identifier: MIT
"""Replay one saved full canonical walk; synthetic bindings are CPU tests only."""
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

H = Path(__file__).resolve().parent
R = H.parents[3]
E = H.parents[1]
OLD = E / 'r843-indexer-word-model256k'
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


assert all(os.environ.get(k) == '-1' for k in
           ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'])
contract = read(H / 'method-contract.json')
for name, pin in contract['source_sha256'].items():
    assert sha(H / name) == pin, name
worker = module('q8_canonical_worker', H / 'core-case.py')
review = module('q8_canonical_review', H / 'review.py')
walk = module('q8_canonical_walk', H / 'walk-review.py')
p = read(OLD / 'window-plan.json')
base = OLD / p['label']
p.update(schema='synapse-lie.q8-weight-hint-model256k.v1', CPU_fixture=True,
         case_specs=contract['case_specs'], method_only=True)
stem = '0-control-warmup'
refused = []


def reject(name, call):
    try:
        call()
    except (AssertionError, KeyError, ValueError, RuntimeError):
        refused.append(name)
    else:
        raise AssertionError('Accepted invalid canonical evidence: ' + name)


with tempfile.TemporaryDirectory(prefix='CPU-canonical-', dir=H) as tmp:
    root = Path(tmp)
    for name in ['core-case.py', 'review.py', 'walk-review.py']:
        shutil.copyfile(H / name, root / name)
    for name in ['tokens.json', 'reference-frontiers.json']:
        os.link(base / name, root / name)
    os.link(base / (stem + '.jsonl'), root / (stem + '.jsonl'))
    for suffix in ['.log', '-storage.json']:
        shutil.copyfile(base / (stem + suffix), root / (stem + suffix))
    # These are explicitly CPU-created loaded-image receipts. No device load,
    # numerical execution or current-model route is claimed by this replay.
    source = E / 'r864-q8-weight-hint-model-route'
    prior = read(source / 'window-plan.json')
    p['expected_images'] = prior['expected_images']
    for role in ['cu', 'hint']:
        original = R / prior['local_inputs']['expected-' + role + '.hsaco']
        shutil.copyfile(original, root / ('expected-' + role + '.hsaco'))
    fake = root / 'fixture-model'
    fake.write_text('#!' + sys.executable + '\nraise SystemExit(7)\n')
    fake.chmod(0o500)
    inputs = ['core-case.py', 'review.py', 'walk-review.py', 'tokens.json',
              'reference-frontiers.json', 'expected-cu.hsaco', 'expected-hint.hsaco', 'fixture-model']
    p['staged_sha256'] = {n:sha(root/n) for n in inputs}
    p['staged_sizes'] = {n:(root/n).stat().st_size for n in inputs}
    (root / 'plan.json').write_text(json.dumps(p))
    os.environ['LIE_DIAG_Q8_WEIGHT_CACHE_HINT'] = 'CPU-invalid-inheritance'
    os.environ['LIE_DIAG_Q8_WEIGHT_CACHE_HINT_COUNTS'] = '1'
    os.environ['LD_PRELOAD'] = 'CPU-invalid-inheritance'
    for index, spec in enumerate(p['case_specs']):
        argv, env = worker.arguments(root, index, p)
        assert argv[0] == str(fake) and '--mtp' not in argv
        assert env['LIE_DIAG_Q8_WEIGHT_CACHE_HINT'] == str(int(spec['candidate']))
        assert env['LIE_DIAG_Q8_WEIGHT_CACHE_HINT_COUNTS'] == '0'
        assert 'LD_PRELOAD' not in env and 'LIE_DIAG_INDEXER_WORD_MARK' not in env
    for name in ['LIE_DIAG_Q8_WEIGHT_CACHE_HINT', 'LIE_DIAG_Q8_WEIGHT_CACHE_HINT_COUNTS', 'LD_PRELOAD']:
        del os.environ[name]
    image = root / (stem + '-images')
    image.mkdir()
    targets = []
    for role, kind in p['case_specs'][0]['loaded_roles'].items():
        raw = (root / ('expected-' + kind + '.hsaco')).read_bytes()
        for name in ['expected-' + role + '.hsaco', 'loaded-' + role + '-storage.hsaco']:
            (image / name).write_bytes(raw)
        targets.append(dict(name=role, expected_prefix_bytes=len(raw), loaded_storage_bytes=len(raw)))
    loaded = dict(passed=True, memory_objects_observed=2, targets=targets)
    (image / 'loaded-codeobjects.json').write_text(json.dumps(loaded))
    record = worker.record(root, 0, p)
    command_path = root / (stem + '-command.json')
    command_path.write_text(json.dumps(record))
    (root / (stem + '-exit.json')).write_text(json.dumps(
        dict(actual_exit_code=0, model_exit_code=0, model_timed_out=False, error=None)))
    proof = review.case(root, 0, p)
    assert proof['passed'] and len(proof['points']) == 128
    assert proof['points'][0]['context'] == 2048 and proof['points'][-1]['context'] == 262144
    for name, mutate in [
        ('wrong-selector', lambda x:x['env_delta'].update(LIE_DIAG_Q8_WEIGHT_CACHE_HINT='1')),
        ('hot-counts-on', lambda x:x['env_delta'].update(LIE_DIAG_Q8_WEIGHT_CACHE_HINT_COUNTS='1')),
        ('wrong-chunk', lambda x:x['argv'].__setitem__(x['argv'].index('--prefill-chunk')+1, '1024')),
        ('wrong-suite', lambda x:x['argv'].__setitem__(x['argv'].index('--suite')+1, 'lite')),
        ('RAM-cache-on', lambda x:x['argv'].__setitem__(x['argv'].index('--kv-cache-ram-mb')+1, '4096')),
        ('missing-256K', lambda x:x['argv'].__setitem__(x['argv'].index('--ctx-max')+1, '131072')),
    ]:
        wrong = copy.deepcopy(record)
        mutate(wrong)
        command_path.write_text(json.dumps(wrong))
        reject(name, lambda:review.case(root, 0, p))
    command_path.write_text(json.dumps(record))
    target = image / 'loaded-candidate-storage.hsaco'
    raw = target.read_bytes()
    target.write_bytes(raw + b'x')
    reject('wrong-loaded-image-size', lambda:review.case(root, 0, p))
    target.write_bytes(raw)
    jobs = {}
    for line in (root / (stem + '.jsonl')).open():
        value = json.loads(line)
        if value['event'] in ['job', 'walk_point']:
            jobs[value['event']] = value
        if len(jobs) == 2:
            break
    for name, field, value in [('wrong-PP', 'prefill_tokens', 4096),
                               ('wrong-TG', 'output_tokens', 127),
                               ('MTP-on', 'mtp_accepted_tokens', 1),
                               ('prefix-replay', 'checkpoint_replayed_tokens', 1),
                               ('zero-decode-time', 'decode_ns', 0),
                               ('zero-prefill-time', 'prefill_ns', 0)]:
        wrong = copy.deepcopy(jobs['job'])
        wrong[field] = value
        reject(name, lambda wrong=wrong:walk.job_check(2048, wrong, jobs['walk_point'], None, 262144))
    runs = [dict(case=s['name'], candidate=s['candidate'], performance_assessed=s['measured'],
                 points=copy.deepcopy(proof['points'])) for s in p['case_specs']]
    for run in runs:
        run['points'][0]['prefill_ns'] = (1 if run['case'].endswith('warmup') else
                                         90 if run['case'] == 'candidate-a' else
                                         110 if run['case'] == 'candidate-b' else 100)
    rates = review.rates(runs, p)
    assert len(rates) == 128 and rates[0]['PP_delta_percent'] == 0
    assert rates[0]['control']['PP'] == rates[0]['candidate']['PP'] == 2048e9 / 100
    wrong = copy.deepcopy(runs)
    wrong[2], wrong[3] = wrong[3], wrong[2]
    reject('wrong-ABBA-order', lambda:review.rates(wrong, p))
    wrong = copy.deepcopy(p)
    wrong['depths'] = wrong['depths'][:-1]
    reject('last-frontier-omitted', lambda:walk.walk(root, stem, wrong, None))
    # Preserve the real status of an actual CPU-only failing executable.
    failed = root / 'failed-child'
    failed.mkdir()
    shutil.copyfile(fake, failed / 'fixture-model')
    (failed / 'fixture-model').chmod(0o500)
    (failed / 'plan.json').write_text(json.dumps(p))
    for role in ['cu', 'hint']:
        shutil.copyfile(root / ('expected-' + role + '.hsaco'), failed / ('expected-' + role + '.hsaco'))
    result = subprocess.run([sys.executable, '-B', str(H / 'core-case.py'), str(failed), '0'],
                            capture_output=True, timeout=20)
    actual = read(failed / (stem + '-exit.json'))
    assert result.returncode == actual['actual_exit_code'] == actual['model_exit_code'] == 7
out = dict(passed=True, CPU_only=True, GPU_used=False, actual_model_run=False,
    source_contract_sha256=sha(H / 'method-contract.json'), saved_full128_frontier_walk_verified=True,
    original_walk_source_sha256=sha(base / (stem + '.jsonl')),
    loaded_receipts_are_CPU_fixtures_not_GPU_evidence=True,
    wrong_conditions_refused=refused, actual_failing_CPU_child_exit_preserved=7,
    process_warmups_not_in_measured_rates=True, arithmetic_mean_rate_artifact_rejected=True,
    original_checkpoint_input_and_timing_protocol_retained=True,
    no_new_throughput_result=True, frozen_admission_plan_created=False, future_grant=False,
    source_sha256={n:sha(H/n) for n in ['prepare.py', 'core-case.py', 'review.py', 'walk-review.py', 'check-method.py']})
(H / 'method-checks.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out))
