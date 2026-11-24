# SPDX-License-Identifier: MIT
"""Finish CPU publication after the existing R785 keeper terminates.

This observer never launches or restarts GPU work, admits a successor, changes
the frozen benchmark, or promotes an artifact. It stops on the first failure.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import signal
import sys
import time

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
SCRIPTS = ('collect-normal.py', 'replay-normal.py', 'reconcile-closed-cases.py', 'analyze-result.py',
           'per-call-attribution.py', 'publish-result.py', 'verify-result.py')


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def verified_retained_pair(proof_path, collected_root, want):
    if not proof_path.exists():
        return False
    proof = read(proof_path)
    assert proof['passed'] is True and proof['plan_sha256'] == want
    assert proof['complete_original_model_walks'] == 2 and proof['frontiers_per_walk'] == 128
    assert proof['full_output_streams'] == 256 and proof['output_IDs_per_stream'] == 128
    assert proof['all_output_streams_match_fixed_reference'] is True
    assert proof['new_GPU_work'] is False and proof['model_throughput_assessed'] is False
    strong = read(collected_root / 'strong-closure.json')
    expected = {'4-control-a-case-review.json', '5-candidate-a-case-review.json'}
    assert set(proof['closed_case_reviews_sha256']) == expected
    for name, digest in proof['closed_case_reviews_sha256'].items():
        assert strong['artifact_hashes'][name] == digest == sha(collected_root / name)
    return True


def main():
    plan = read(H / 'window-plan.json')
    want = (H / 'window-plan.sha256').read_text().strip()
    assert sha(H / 'window-plan.json') == want
    assert plan['label'] == 'lie-q2-attention-uniform-keys-normal-model256k-20261106-r785'
    assert not (H / 'verification.json').exists(), 'Collection already exists'
    assert not (H / 'result.json').exists(), 'Publication already exists'
    for name in ('publication-preparation-tests.json', 'postprocessing-checks.json',
                 'publication-guard-checks.json', 'final-verifier-preparation.json'):
        assert read(H / name)['passed'] is True, name
    assert read(H / 'final-verifier-preparation.json')['tested_source_sha256'] == sha(H / 'verify-result.py')
    cases = read(H / 'closed-case-reader-preparation.json')
    assert cases['passed'] and cases['current_model_outputs_read'] is False
    assert cases['tested_source_sha256'] == sha(H / 'reconcile-closed-cases.py')
    for name, digest in read(H / 'postprocessing-checks.json')['source_sha256'].items():
        assert sha(ROOT / name) == digest, name
    if sys.argv[1:] == ['--check-plan']:
        print(json.dumps(dict(passed=True, plan_sha256=want, GPU_used=False,
                              new_admission=False, plan_only=True)))
        return
    assert not sys.argv[1:]
    prepared = read(H / 'finish-preparation-tests.json')
    assert prepared['passed'] is True and prepared['source_sha256'] == sha(Path(__file__))
    pins = {name: sha(H / name) for name in (*SCRIPTS, 'drive-window.py', 'finish-closed.py')}
    pins['thermal-run.py'] = sha(ROOT / 'tools/thermal-run.py')
    with (H / 'finish-closed-start.json').open('x') as output:
        json.dump(dict(plan_sha256=want, source_sha256=pins, GPU_used=False,
                       new_admission=False, artifact_promotion=False), output, indent=2)
        output.write('\n')
    spec = importlib.util.spec_from_file_location('existing_owned_driver', H / 'drive-window.py')
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    for number in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, driver.interrupted)
    started = time.monotonic()
    terminal = H / 'actual-window-driver-result.json'
    next_note = started
    while not terminal.exists():
        now = time.monotonic()
        if now - started >= plan['whole_seconds'] + 600:
            raise TimeoutError('Existing keeper has not terminated; no restart attempted')
        if now >= next_note:
            print(json.dumps(dict(event='waiting_for_existing_keeper',
                                  elapsed_s=round(now - started, 3), GPU_used=False)), flush=True)
            next_note = now + 30
        time.sleep(1)
    actual = read(terminal)
    assert actual['actual_child_exit_code'] == 0 and not actual['timeout'] and actual['error'] is None, actual
    completed = []
    for name in SCRIPTS:
        assert all(sha(H / key) == digest for key, digest in pins.items() if key != 'thermal-run.py')
        assert sha(ROOT / 'tools/thermal-run.py') == pins['thermal-run.py']
        stem = 'terminal-' + name.removesuffix('.py')
        command = [sys.executable, '-B', str(ROOT / 'tools/thermal-run.py'),
                   '--output', str(H / (stem + '-thermal')), '--timeout', '1500',
                   '--limit-c', '98', '--', sys.executable, '-B', str(H / name)]
        result = driver.supervise(command, stem, timeout=1560, heartbeat=30)
        assert result['actual_child_exit_code'] == 0 and not result['timeout'] and result['error'] is None, (name, result)
        completed.append(name)
    assert read(H / 'publication-verification.json')['passed']
    result = dict(passed=True, GPU_used=False, new_admission=False,
                  artifact_promotion=False, plan_sha256=want,
                  steps=completed, elapsed_s=time.monotonic() - started,
                  future_grant=False)
    with (H / 'finish-closed-result.json').open('x') as output:
        json.dump(result, output, indent=2)
        output.write('\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException as error:
        with (H / 'finish-closed-failure.json').open('x') as output:
            json.dump(dict(passed=False, error=repr(error), GPU_used=False,
                           new_admission=False, restart_attempted=False), output, indent=2)
            output.write('\n')
        raise
