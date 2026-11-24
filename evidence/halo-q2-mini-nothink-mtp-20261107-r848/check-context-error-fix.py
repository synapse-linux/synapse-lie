# SPDX-License-Identifier: MIT
"""Compile actual LIE HTTP projection and replay saved client predicates, CPU only."""
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

H = Path(__file__).resolve().parent
root = Path.cwd()
out = H / sys.argv[1]
out.mkdir(exist_ok=False)
compiler = shutil.which('clang')
assert compiler
commands = []
def run(name, argv, extra=None):
    env = dict(os.environ, **(extra or {}))
    p = subprocess.run(argv, env=env, capture_output=True, timeout=60)
    (out / (name + '.stdout')).write_bytes(p.stdout)
    (out / (name + '.stderr')).write_bytes(p.stderr)
    commands.append(dict(name=name, argv=argv, actual_exit_code=p.returncode))
    (out / 'commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    assert p.returncode == 0, (name, p.returncode, p.stderr.decode(errors='replace'))
    return p.stdout

flags = ['-std=c17', '-D_POSIX_C_SOURCE=200809L', '-Wall', '-Wextra', '-Werror',
         '-ffunction-sections', '-fdata-sections', '-Iinclude', '-Isrc']
sources = ['src/http/response.c', 'tests/test_http_errors.c']
outputs = []
for label, options in (
        ('normal', ['-O2']),
        ('sanitized', ['-O1', '-g', '-fno-omit-frame-pointer', '-fsanitize=address,undefined'])):
    binary = out / ('test-http-errors-' + label)
    run(label + '-compile', [compiler, *flags, *options, *sources,
                            '-Wl,--gc-sections', '-ljson-c', '-o', str(binary)])
    raw = run(label + '-run', [str(binary)],
              dict(ASAN_OPTIONS='detect_leaks=1:abort_on_error=1',
                   UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1'))
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == 16 and [r['case'] for r in rows] == list(range(16))
    outputs.append(rows)
assert outputs[0] == outputs[1]

reference = H / 'context-protocol-reference'
receipt = json.loads((reference / 'reference-read-receipt.json').read_bytes())
assert receipt['original_pinned_Harbor_files_unchanged'] and not receipt['harness_patched']
for entry in receipt['files']:
    raw = (reference / 'original' / entry['path']).read_bytes()
    assert len(raw) == entry['bytes'] and hashlib.sha256(raw).hexdigest() == entry['sha256']
def predicate(relative, name):
    path = reference / 'original' / relative
    tree = ast.parse(path.read_bytes())
    nodes = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name]
    assert len(nodes) == 1
    node = nodes[0]
    module = ast.fix_missing_locations(ast.Module(body=[
        ast.parse('from __future__ import annotations\n').body[0], node], type_ignores=[]))
    namespace = {'re': re}
    exec(compile(module, str(path), 'exec'), namespace)
    value = namespace[name]
    if isinstance(value, staticmethod):
        value = value.__func__
    return value
harbor = predicate('harbor/llms/lite_llm.py', '_is_context_length_error')
litellm = predicate('litellm/litellm_core_utils/exception_mapping_utils.py',
                    'is_error_str_context_window_exceeded')
class ErrorFixture(Exception):
    def __init__(self, value):
        self.body = value
        self.error = value['error']
        self.message = self.error['message']
        super().__init__('litellm.BadRequestError: OpenAIException - ' + self.message)

replayed = []
for row in outputs[0]:
    value = ErrorFixture(row['body'])
    h, l = harbor(None, value), litellm(str(value))
    if row['case'] < 2:
        assert h and l
    # Other cases can contain the old diagnostic but are not reclassified by
    # either saved predicate. This includes backend and vision-close failures.
    else:
        assert not h and not l
    replayed.append(dict(case=row['case'], harbor_recognized=h, litellm_recognized=l))

for path in ('tests/test_context_http.py',):
    ast.parse((root / path).read_bytes())
report = dict(passed=True, commands=commands, actual_C_serializations_per_binary=16,
    full_response_translation_unit_compiled=True, unused_output_helpers_linker_discarded=True,
    sanitizers=['address', 'undefined', 'leak'], predicate_replays=replayed,
    predicate_scope='Exact unchanged saved function ASTs, minimal exception fixture; not complete SDK integration.',
    source_sha256={p: hashlib.sha256((root / p).read_bytes()).hexdigest()
                   for p in [*sources, 'tests/test_context_http.py', 'CMakeLists.txt']},
    CTest_run=False, CTest_reason='cmake and ctest are not installed locally; direct compiler execution above.',
    socket_context_fixture_run=False, GPU_work=False, live_run_changed=False,
    live_harness_patched=False, context_recovery_or_task_success_proven=False)
(out / 'review.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
