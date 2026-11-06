# SPDX-License-Identifier: MIT
"""Exercise shared C17 ownership and actual normal-entry include without GPU."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
BUILD = ROOT / 'build/attention-uniform-keys-normal-contract-r781'
BUILD.mkdir(parents=True, exist_ok=True)
commands = []


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(label, argv):
    with (H / (label + '.stdout')).open('xb') as out, (H / (label + '.stderr')).open('xb') as err:
        child = subprocess.run(list(map(str, argv)), cwd=ROOT, env=environment,
                               stdout=out, stderr=err, timeout=120)
    commands.append(dict(label=label, argv=list(map(str, argv)), actual_exit_code=child.returncode))
    (H / 'local-commands.json').write_text(json.dumps(commands, indent=2) + '\n')
    assert child.returncode == 0, label


environment = dict(os.environ, HIP_VISIBLE_DEVICES='-1', ROCR_VISIBLE_DEVICES='-1',
    CUDA_VISIBLE_DEVICES='-1', ASAN_OPTIONS='detect_leaks=1:abort_on_error=1',
    UBSAN_OPTIONS='halt_on_error=1')
composer = ROOT / 'tools/qualification/attention-uniform-keys-compose.py'
spec = importlib.util.spec_from_file_location('qualified_body_composer', composer)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
body = module.generate()['attention-uniform-keys-body.hpp'].encode()
assert hashlib.sha256(body).hexdigest() == '4736a4662b862ae07f0aa087c286fe7427c684e64b11a27f3a220551ec05c62b'
(BUILD / 'attention-uniform-keys-body.hpp').write_bytes(body)
flags = ['-O2', '-g', '-UNDEBUG', '-Wall', '-Wextra', '-Werror',
    '-ffunction-sections', '-fdata-sections', '-Iinclude', '-Itools/qualification',
    '-Ikernels/hip', '-DLIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DEFAULT=1',
    '-DLIE_QWEN_ATTENTION_QK_TAGGED_MODEL_DIAGNOSTIC=0']
common = ['tools/qualification/attention-query-group-plan.c', 'src/models/qwen_attention_view.c',
          'src/models/qwen_attention_model.c', 'src/models/qwen_attention.c', 'src/dispatch.c']
executed = []
for mode in ('normal', 'sanitized'):
    extra = [] if mode == 'normal' else ['-fsanitize=address,undefined', '-fno-omit-frame-pointer', '-fno-pie']
    link = [] if mode == 'normal' else ['-fsanitize=address,undefined', '-no-pie']
    objects = []
    for index, path in enumerate(common):
        target = BUILD / (mode + '-shared-' + str(index) + '.o')
        run(mode + '-compile-shared-' + str(index), ['/usr/bin/cc', '-std=c17', *flags, *extra,
            '-c', path, '-o', target])
        objects.append(target)
    target = BUILD / ('model-' + mode)
    run(mode + '-compile-model', ['/usr/bin/cc', '-std=c17', *flags, *extra,
        'tools/qualification/test-attention-tagged-model.c',
        'src/models/qwen_attention_tagged_submit.c', *objects, *link, '-Wl,--gc-sections', '-o', target])
    run(mode + '-model', [target])
    executed.append(mode + '-model')
    entries = [('prune', 'tools/qualification/test-attention-qk-entry.cpp'),
               ('tagged', 'tools/qualification/test-attention-qk-tagged-entry.cpp'),
               ('uniform', 'tests/test_qwen_attention_uniform_keys_entry.cpp')]
    for name, path in entries:
        target = BUILD / (mode + '-entry-' + name)
        run(mode + '-compile-entry-' + name, ['/usr/bin/c++', '-std=c++20', *flags, *extra,
            path, *objects, *link, '-Wl,--gc-sections', '-o', target])
        run(mode + '-entry-' + name, [target])
        executed.append(mode + '-entry-' + name)
    for name, definition in [('present', None), ('null-early', '-DLIE_TEST_ATTN_TAGGED_NULL_EARLY=1'),
                             ('null-late', '-DLIE_TEST_ATTN_TAGGED_NULL_LATE=1')]:
        target = BUILD / (mode + '-residency-' + name)
        run(mode + '-compile-residency-' + name, ['/usr/bin/c++', '-std=c++20', *flags, *extra,
            *([definition] if definition else []), 'tests/test_qwen_attention_tagged_residency.cpp',
            *link, '-o', target])
        run(mode + '-residency-' + name, [target])
        executed.append(mode + '-residency-' + name)
assert len(executed) == 14
sources = common + [str(composer.relative_to(ROOT)), 'src/models/qwen_attention_tagged_submit.c',
    'kernels/hip/qwen_flash/attention_uniform_keys_normal.hip',
    'kernels/hip/qwen_flash/attention_uniform_keys_normal_entry.inc',
    'cmake/qwen-attention-tagged-model.cmake', 'cmake/qwen-matrix.cmake',
    'tools/qualification/test-attention-qk-entry.cpp',
    'tools/qualification/test-attention-qk-tagged-entry.cpp',
    'tests/test_qwen_attention_uniform_keys_entry.cpp',
    'tools/qualification/attention_tagged_model/CMakeLists.txt']
out = dict(passed=True, GPU_used=False, model_inference=False,
    actual_programs=executed, normal_and_ASan_UBSan_LSan=True,
    body_matches_qualified_R777_R780_SHA256=True,
    source_sha256={name: sha(ROOT / name) for name in sources},
    actual_HIP_compilation=False, actual_CTest_execution=False,
    normal_artifact_or_default_dispatch_qualified=False, new_model_rates=False)
(H / 'local-checks.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(dict(passed=True, programs=len(executed), GPU_used=False)))
