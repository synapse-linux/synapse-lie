# SPDX-License-Identifier: MIT
"""Native CLI parser/refusal checks only; never creates a model or device."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile

binary, root = sys.argv[1:]
with tempfile.TemporaryDirectory(prefix='tensorfold-cli-', dir=root) as temporary:
    directory = Path(temporary)
    tokens = directory / 'tokens'
    tokens.write_text('1 2\n')
    output = directory / 'refused.jsonl'
    base = [binary, '--root', root, '--model', '/not-a-model', '--tokens', str(tokens), '--output', str(output)]
    cases = [['--temperature', 'nan'], ['--top-p', '1.1'], ['--top-k', '-1'], ['--seed', '18446744073709551616'],
             ['--concurrency', '0'], ['--slots', '9'], ['--depth', '16'], ['--repetitions', '0'],
             ['--context', '1'], ['--output-tokens', '4294967295'], ['--unknown', '1']]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', LC_ALL='C', ASAN_OPTIONS='detect_leaks=1')
    for extra in cases:
        result = subprocess.run(base + extra, capture_output=True, env=env, timeout=15)
        assert result.returncode == 2, (extra, result.returncode, result.stderr)
        assert not output.exists()
    for bad in ['-1', '2147483648', '1 garbage']:
        tokens.write_text(bad)
        result = subprocess.run(base, capture_output=True, env=env, timeout=15)
        assert result.returncode == 2 and not output.exists(), (bad, result.returncode, result.stderr)
print('Complete-path CLI: 14 parser/admission refusals PASS (NO MODEL OR GPU)')
