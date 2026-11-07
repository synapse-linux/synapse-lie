# SPDX-License-Identifier: MIT
"""Bounded CPU verification only; no HIP build, GPU launch or model request."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT = HERE / sys.argv[1]
OUT.mkdir(exist_ok=False)
Q = ROOT / 'tools/qualification'
commands = []


def run(name, argv, expected=0):
    result = subprocess.run([str(x) for x in argv], cwd=ROOT, capture_output=True,
                            timeout=180, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
    (OUT / (name + '.stdout')).write_bytes(result.stdout)
    (OUT / (name + '.stderr')).write_bytes(result.stderr)
    commands.append(dict(name=name, argv=[str(x) for x in argv],
                         actual_exit_code=result.returncode, expected_exit_code=expected))
    (OUT / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    if result.returncode != expected:
        raise ValueError('Unexpected actual CPU verification status: ' + name)
    return result


run('qualification-controls', [sys.executable, '-B', Q / 'test-ssm-weight-stream-qualification.py'])
run('WGP-sentinel-policy-controls', [sys.executable, '-B', Q / 'test-ssm-weight-stream-audit.py'])
run('original-numerical-oracle-controls', [sys.executable, '-B', Q / 'test-ssm-reviewer-dispatch.py'])
run('sentinel-source', [sys.executable, '-B', Q / 'ssm-weight-stream-sentinel-compose.py', OUT / 'sentinel'])
run('complete-qualifier-source', [sys.executable, '-B', Q / 'ssm-weight-stream-qualification-compose.py', OUT / 'qualifier'])

header = OUT / 'private-ABI.c'
header.write_text('''/* SPDX-License-Identifier: MIT */
#include "ssm-weight-stream-probe.h"
typedef bool (*expected_type)(const void *,const void *,const float *,const float *,
    float *,float *,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,void *);
_Static_assert(_Generic(&lie_qualify_ssm_weight_stream,expected_type:1,default:0),
    "Private qualifier's complete C17 ABI differs");
''')
run('C17-private-ABI', ['clang', '-std=c17', '-Wall', '-Wextra', '-Werror',
                      '-I' + str(Q), '-fsyntax-only', header])

sources = [Q / name for name in [
    'ssm-weight-stream-probe.h', 'ssm-weight-stream-qualification-compose.py',
    'test-ssm-weight-stream-qualification.py', 'ssm-weight-stream-audit.py',
    'ssm-weight-stream-sentinel-compose.py', 'test-ssm-weight-stream-audit.py',
    'ssm_weight_stream_component/CMakeLists.txt', 'ssm_weight_stream_build/CMakeLists.txt',
    'ssm-cu-mode-qualification-compose.py', 'ssm-epilogue-vector-audit.py',
    'ssm-wave16-gpu.cpp', 'review-ssm-wave16.py', 'review-ssm-register-b.py',
    'review-ssm-grid4-fixed.py', 'test-ssm-reviewer-dispatch.py',
    'test-ssm-cu-mode-qualification.py', 'test-ssm-epilogue-vector-audit.py']]
sources.append(Path(__file__).resolve())
old = json.loads((ROOT / 'evidence/q2-ar-prefill-recovery-20261019/r878-ssm-weight-stream-preparation/final/qualification.json').read_text())
unchanged = all(hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest
                for name, digest in old['source_sha256'].items())
assert unchanged
result = dict(passed=True, actual_commands=len(commands),
    CPU_checker_processes=3, private_C17_ABI_compiled=True,
    prior_R878_source_pins_match=True,
    complete_HIP_operator_compiled=False, sentinel_compiled=False,
    numerical_GPU_qualified=False, performance_measured=False,
    normal_default_changed=False, CTest_executed=False,
    source_sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in sources},
    qualifier_composition=json.loads((OUT / 'qualifier/qualification-composition.json').read_text()),
    sentinel_composition=json.loads((OUT / 'sentinel/composition.json').read_text()))
(OUT / 'qualification.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({k: v for k, v in result.items() if k not in
                 ['source_sha256', 'qualifier_composition', 'sentinel_composition']}))
