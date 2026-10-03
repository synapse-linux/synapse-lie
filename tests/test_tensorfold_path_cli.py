# SPDX-License-Identifier: MIT
"""Native CLI parser/refusal checks only; never creates a model or device."""
from pathlib import Path
import os
import json
import subprocess
import sys
import tempfile

binary, root, fixture, direct = sys.argv[1:]
with tempfile.TemporaryDirectory(prefix='tensorfold-cli-', dir=root) as temporary:
    directory = Path(temporary)
    tokens = directory / 'tokens'
    tokens.write_text('1 2\n')
    output = directory / 'refused.jsonl'
    base = [binary, '--root', root, '--model', '/not-a-model', '--tokens', str(tokens), '--output', str(output)]
    cases = [['--temperature', 'nan'], ['--top-p', '1.1'], ['--top-k', '-1'], ['--seed', '18446744073709551616'],
             ['--concurrency', '0'], ['--slots', '9'], ['--depth', '16'], ['--repetitions', '0'],
             ['--context', '1'], ['--output-tokens', '4294967295'], ['--unknown', '1'],
             ['--drafts', 'true'], ['--drafts', 'ON'], ['--drafts', 'on', '--depth', '0'], ['--drafts']]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', LC_ALL='C', ASAN_OPTIONS='detect_leaks=1')
    for extra in cases:
        result = subprocess.run(base + extra, capture_output=True, env=env, timeout=15)
        assert result.returncode == 2, (extra, result.returncode, result.stderr)
        assert not output.exists()
    for bad in ['-1', '2147483648', '1 garbage']:
        tokens.write_text(bad)
        result = subprocess.run(base, capture_output=True, env=env, timeout=15)
        assert result.returncode == 2 and not output.exists(), (bad, result.returncode, result.stderr)
    tokens.write_text('1 2\n')
    fixture_env = dict(env, ASAN_OPTIONS='detect_leaks=0')  # CPython/process-lifetime fixture only.
    for entry in [[binary], [sys.executable, '-B', direct]]:
        for drafts in ['on', 'off']:
            argv = entry + ['--root', fixture, '--model', '/fixture', '--tokens', str(tokens), '--output', str(output),
                            '--context', '64', '--slots', '2', '--depth', '6', '--concurrency', '2',
                            '--output-tokens', '4', '--warmups', '0', '--repetitions', '1', '--temperature', '1',
                            '--seed', '18446744073709551615', '--drafts', drafts]
            result = subprocess.run(argv, capture_output=True, env=fixture_env, timeout=15)
            assert result.returncode == 0, (entry, drafts, result.returncode, result.stderr)
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            assert rows[0]['fixture'] == rows[2]['fixture'] == 'CPU_ONLY_NO_MODEL'
            assert rows[2]['draft'] == (drafts == 'on') and rows[-1]['exit_code'] == 0
            output.unlink()
print('Complete-path CLI: 18 refusals and 4 draft-mode transfers PASS (CPU FIXTURE ONLY; NO MODEL OR GPU)')
