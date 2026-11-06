# SPDX-License-Identifier: MIT
"""CPU metadata fixtures; no actual HIP build review can pass without artifacts."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile

H = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('review', H / 'build-review.py')
review = importlib.util.module_from_spec(spec); spec.loader.exec_module(review)

rows = [dict(label=name, argv=['CPU-fixture-not-an-executed-build'], actual_exit_code=0,
             error=None, stdout='fixture.stdout', stderr='fixture.stderr') for name in review.LABELS]
review.commands(rows)
refused = []
def reject(name, call):
    try:
        call()
    except (ValueError, OSError):
        refused.append(name)
    else:
        raise AssertionError('Invalid actual-build evidence was accepted: ' + name)

for key, value in [('actual_exit_code', 1), ('actual_exit_code', False),
                   ('actual_exit_code', 0.0), ('error', 'TimeoutExpired'), ('argv', []), ('argv', [1])]:
    bad = copy.deepcopy(rows);bad[0][key] = value
    reject('command-' + key + '-' + repr(value), lambda: review.commands(bad))
reject('missing-command', lambda: review.commands(rows[:-1]))
reject('duplicate-command', lambda: review.commands(rows + rows[:1]))
bad = copy.deepcopy(rows);bad[0], bad[1] = bad[1], bad[0]
reject('reordered-command', lambda: review.commands(bad))

with tempfile.TemporaryDirectory(prefix='q8-review-method-CPU-') as temp:
    root = Path(temp)
    build = root / 'build'
    expected = [build / 'CU.o', build / 'WGP.o']
    log = '# ninja log v7\n1\t2\t100\tCU.o\t1234abcd\n2\t3\t101\tWGP.o\t1234abce\n'
    actual = review.compiled_objects(log, build, expected)
    assert len(actual) == 2
    # Unrelated Ninja custom outputs may have no mtime; they cannot establish
    # either required numerical compilation and must not invalidate real ones.
    assert len(review.compiled_objects(log + '0\t1\t0\tunrelated-stamp\t1234abcf\n', build, expected)) == 2
    for name, bad in [('wrong-version', log.replace('v7', 'v5')),
                      ('missing-object', log.replace('2\t3\t101\tWGP.o\t1234abce\n', '')),
                      ('duplicate-object', log + log.splitlines()[1] + '\n'),
                      ('negative-stamp', log.replace('\t100\t', '\t-1\t')),
                      ('zero-stamp', log.replace('\t100\t', '\t0\t')),
                      ('bad-hash', log.replace('1234abcd', 'not-hex')),
                      ('reversed-times', log.replace('1\t2\t', '3\t2\t')),
                      ('missing-field', log.replace('\t1234abcd', ''))]:
        reject(name, lambda b=bad: review.compiled_objects(b, build, expected))
    # Actual standalone verifier must return1 on an incomplete scope; never a
    # positive mock-GPU/build verdict. Preserve that expected real exit.
    (root / 'plan.json').write_text(json.dumps(dict(GPU_masked=True)))
    result = subprocess.run([sys.executable, '-B', str(H / 'build-review.py'), str(root)],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 1
    failed = json.loads((root / 'independent-review.json').read_bytes())
    assert failed['passed'] is False and 'Missing or excessive actual build evidence' in failed['error']
    cli = dict(actual_exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr,
               incomplete_actual_scope_refused=True)

report = dict(passed=True, CPU_only=True, metadata_mutants_refused=len(refused),
    refusal_names=refused, actual_standalone_missing_build=cli,
    actual_HIP_build_review_passed=False, actual_HIP_compile=False, GPU_used=False,
    model_inference=False, future_grant=False)
with (H / 'review-contract-checks.json').open('x') as output:
    json.dump(report, output, indent=2);output.write('\n')
print(json.dumps(dict(passed=True, metadata_mutants_refused=len(refused),
    actual_missing_build_CLI_exit=result.returncode, actual_HIP_build_review_passed=False)))
