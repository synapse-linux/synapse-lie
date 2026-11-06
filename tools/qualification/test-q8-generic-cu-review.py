# SPDX-License-Identifier: MIT
"""Run real reader/generator processes; CPU fixtures are not GPU acceptance."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('checker', 'generator', 'sanitized-checker', 'sanitized-generator'):
        p.add_argument('--' + key, required=True, type=Path)
    destination = p.add_mutually_exclusive_group(required=True)
    destination.add_argument('--output', type=Path)
    destination.add_argument('--output-root', type=Path)
    a = p.parse_args()
    if a.output_root is not None:
        a.output = Path(tempfile.mkdtemp(prefix='review-', dir=a.output_root)) / 'checks.json'
    records = []
    def run(argv, code, error=None):
        r = subprocess.run([str(v) for v in argv], text=True, capture_output=True, timeout=600, check=False)
        records.append(dict(argv=[str(v) for v in argv], actual_exit_code=r.returncode,
                            expected_exit_code=code, stdout=r.stdout, stderr=r.stderr))
        if r.returncode != code or (error is not None and error not in r.stderr):
            raise ValueError('Reader test did not produce the required result: ' + repr(records[-1]))
        return r
    passed = False
    try:
        with tempfile.TemporaryDirectory(prefix='q8-generic-reader-', dir=a.output.parent) as temporary:
            root = Path(temporary)
            fixtures = root / 'fixtures.jsonl'
            run([sys.executable, '-B', Path(__file__).with_name('test-review-q8-generic-cu.py'), fixtures], 0)
            for mode, generator in (('normal', a.generator), ('sanitized', a.sanitized_generator)):
                run([generator.resolve(), root / (mode + '-framing.gz')], 0)
            archive = root / 'complete.gz'
            run([a.generator.resolve(), '--generate', archive, '0'], 0)
            with archive.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            for checker in (a.checker, a.sanitized_checker):
                r = run([checker.resolve(), archive], 0)
                result = json.loads(r.stdout)
                if result != dict(passed=True, records=594, numerical_pairs=90, full_FP64_rows=204408,
                                  timed_pairs=504, GPU_origin_verified=False, model_inference=False):
                    raise ValueError('Incomplete full archive coverage')
            run([sys.executable, '-B', Path(__file__).with_name('review-q8-generic-cu.py'),
                 '--archive', archive, '--transcript', fixtures, '--checker', a.checker.resolve(),
                 '--output', root / 'end-to-end.json'], 0)
            expected = {1: 'full output', 2: 'FP64 witness', 3: 'full output',
                        4: 'operand, guard', 5: 'operand, guard', 6: 'full output',
                        7: 'Timed complete output', 8: 'operand, guard', 9: 'Short complete'}
            for defect in range(1, 10):
                mutant = root / f'defect-{defect}.gz'
                run([a.sanitized_generator.resolve(), '--generate', mutant, str(defect)], 0)
                for checker in (a.checker, a.sanitized_checker):
                    run([checker.resolve(), mutant], 1, expected[defect])
            # The archive parser must reject empty/incomplete prefixes in its own
            # CLI too; framing unit checks separately cover trailing/CRC errors.
            for name, payload in (('empty.gz', b''), ('short.gz', b'\x1f\x8b')):
                path = root / name; path.write_bytes(payload)
                for checker in (a.checker, a.sanitized_checker):
                    run([checker.resolve(), path], 1)
        passed = True
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        records.append(dict(error=repr(error)))
    report = dict(passed=passed, commands=records, CPU_generated_archive_sha256=locals().get('digest'),
                  GPU_used=False, model_inference=False, actual_GPU_qualification=False)
    with a.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False); stream.write('\n')
    print(json.dumps(dict(passed=passed, commands=len(records), GPU_used=False)))
    return 0 if passed else 1


if __name__ == '__main__':
    raise SystemExit(main())
