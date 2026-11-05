# SPDX-License-Identifier: MIT
"""Read-only full replay of R750 through a temporary path-layout projection.

The frozen failed reviewer, plan, raw arrays, logs and numerical reader remain
unchanged. Only aliases for its two expected directory/log names are supplied.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import tempfile
import time

ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/lie-ssm-cu-mode-20261105-r750')
EXPECTED_PLAN = 'e81cbe4e2fd0cd2ccca42b69f8e52304119f6737bc6928e41ef2b6897124a279'
os.environ.update(HIP_VISIBLE_DEVICES='-1', ROCR_VISIBLE_DEVICES='-1', CUDA_VISIBLE_DEVICES='-1',
    OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
os.nice(10)
resource.setrlimit(resource.RLIMIT_CPU, (600, 600))
signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Saved replay wall deadline')))
signal.alarm(700)
peaks = []


def thermal(*_):
    values = [int(p.read_text()) for hw in Path('/sys/class/hwmon').glob('hwmon*')
        if (hw / 'name').exists() and (hw / 'name').read_text().strip() == 'k10temp'
        for p in hw.glob('temp*_input')]
    assert values and all(-20000 < t <= 100000 for t in values)
    peaks.append(max(values))


def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


started = time.monotonic()
signal.signal(signal.SIGVTALRM, thermal)
signal.setitimer(signal.ITIMER_VIRTUAL, 1, 1)
thermal()
assert sha(ROOT / 'plan.json') == EXPECTED_PLAN
plan = json.loads((ROOT / 'plan.json').read_bytes())
strong = json.loads((ROOT / 'strong-closure.json').read_bytes())
release = json.loads((ROOT / 'release.json').read_bytes())
assert release['strong_closure_sha256'] == sha(ROOT / 'strong-closure.json')
assert not strong['passed'] and not release['passed']
assert strong['commands'] == [dict(case='numerical', index=0, actual_exit_code=0)]
for name, want in strong['artifact_hashes'].items():
    assert sha(ROOT / name) == want, name
case = ROOT / 'numerical'
original_failure_sha = sha(ROOT / 'independent-review.json')
child_sha = plan['child_plan_sha256']['numerical']
assert sha(case / 'plan.json') == child_sha
assert json.loads((case / 'fixture-exit.json').read_bytes())['actual_exit_code'] == 0
aliases = {}
with tempfile.TemporaryDirectory(prefix='lie-r750-saved-view-') as temporary:
    view = Path(temporary)
    for n in ('plan.json', 'fixture-exit.json', 'arrays.bin.gz', 'arrays.bin.gz.witness.jsonl'):
        (view / n).symlink_to(case / n)
    (view / 'fixture.jsonl').symlink_to(case / 'fixture.stdout.jsonl')
    aliases['fixture.jsonl'] = 'numerical/fixture.stdout.jsonl'
    (view / 'loaded-images').mkdir()
    for n in ('loaded-codeobjects.json', 'expected-parent.hsaco', 'expected-candidate.hsaco',
              'loaded-parent-storage.hsaco', 'loaded-candidate-storage.hsaco'):
        (view / 'loaded-images' / n).symlink_to(case / n)
        aliases['loaded-images/' + n] = 'numerical/' + n
    spec = importlib.util.spec_from_file_location('saved_ssm_reader', ROOT / 'review-ssm-cu-mode.py')
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    result = reader.check(view, child_sha)
assert result['passed'] and result['full_array_pairs'] == 22 and result['fp64_witness_pairs'] == 44
assert result['private_full_array_pairs'] == 10 and result['native_tail_control_cases'] == 6
assert len(result['timing']['pairs']) == 8
for name, want in strong['artifact_hashes'].items():
    assert sha(ROOT / name) == want, name
assert sha(ROOT / 'independent-review.json') == original_failure_sha
thermal()
print(json.dumps(dict(passed=True, GPU_used=False, new_GPU_launch=False,
    scope='CPU-only replay over original hash-verified outputs with path aliases',
    original_frozen_review_preserved=True, original_frozen_review_sha256=original_failure_sha,
    numerical_oracles_modified=False, array_or_log_or_plan_bytes_modified=False,
    aliases=aliases, plan_sha256=EXPECTED_PLAN,
    artifact_hashes_verified=strong['artifact_hashes'],
    artifact_hashes_reverified_after_replay=True, full_array_cpu_replay=result,
    raw_arrays_path=str(case / 'arrays.bin.gz'), raw_arrays_bytes=(case / 'arrays.bin.gz').stat().st_size,
    CPU_peak_mC=max(peaks), elapsed_s=time.monotonic() - started,
    normal_default_changed=False, model_inference=False, model_performance_assessed=False,
    quality_assessed=False, future_grant=False)))
