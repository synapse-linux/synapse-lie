# SPDX-License-Identifier: MIT
"""Compile-time backend contract; no model, GPU or network request."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

binary, backend = sys.argv[1:]
environment = {k: v for k, v in os.environ.items() if not k.startswith('LIE_AGENT_')}

def call(*args, code=0, env=environment):
    result = subprocess.run([binary, *args], env=env, capture_output=True, text=True, timeout=10)
    assert result.returncode == code, (args, result.returncode, result.stdout, result.stderr)
    assert 'AddressSanitizer' not in result.stderr and 'runtime error:' not in result.stderr, result.stderr
    return result

info = json.loads(call('--build-info').stdout)
assert info['inference_backend'] == backend, info
help_text = call('--help').stdout
assert 'Inference backend: '+backend in help_text
assert '--backend MODE' not in help_text
assert ('--model-path PATH' in help_text) == (backend == 'NATIVE')
assert ('--endpoint URL' in help_text) == (backend == 'REMOTE')
with tempfile.TemporaryDirectory(prefix='lie-agent-build-contract-') as temporary:
    state = Path(temporary)/'state'
    base = ['run', '--model', 'fixture', '--prompt', 'Never run', '--state-dir', str(state)]
    for value in ('http', 'native', 'remote'):
        assert 'selected at build time' in call(*base, '--backend', value, code=2).stderr
    assert not state.exists()
    assert 'CMake configure time' in call(*base, code=2,
        env=dict(environment, LIE_AGENT_BACKEND='native' if backend == 'REMOTE' else 'http')).stderr
    assert not state.exists()
    wrong = ['--model-path', ':fixture:'] if backend == 'REMOTE' else ['--endpoint', 'http://127.0.0.1:1/v1/chat/completions']
    rejected = call(*base, *wrong, code=2)
    assert ('NATIVE build' if backend == 'REMOTE' else 'REMOTE build') in rejected.stderr
    assert not (state/'sessions').exists()
    if backend == 'REMOTE':
        assert '--chunk requires a NATIVE build' in call(*base, '--chunk', '2048', code=2).stderr
print('Build backend identity and runtime-switch rejection passed; no inference.')
