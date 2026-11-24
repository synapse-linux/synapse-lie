# SPDX-License-Identifier: MIT
"""Replay the reached missing-header error from the actual configured command.

Only literal quoted headers are checked; this is not a CMake/HIP compilation,
preprocessor, numerical gate or performance test.
"""
import hashlib
import json
from pathlib import Path
import re
import shlex

H = Path(__file__).resolve().parent
read = lambda path: json.loads(path.read_bytes())
plan = read(H / 'masked-build-plan.json')
root = H / plan['label'] / 'workspace'
remote = '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/' + plan['label'] + '/workspace'
database = read(root / 'build/runtime/compile_commands.json')
row, = [value for value in database if Path(value['file']).name == 'attention_uniform_keys_normal.hip']
args = shlex.split(row['command'])
includes = [Path(arg[2:].replace(remote, str(root))) for arg in args if arg.startswith('-I')]
body = root / 'build/runtime/lie-attention-tagged/generated/attention-uniform-keys-body.hpp'
assert hashlib.sha256(body.read_bytes()).hexdigest() == '4736a4662b862ae07f0aa087c286fe7427c684e64b11a27f3a220551ec05c62b'
headers = re.findall(r'^\s*#include\s+"([^"]+)"', body.read_text(), flags=re.M)
assert 'scalar.hpp' in headers and 'f16_math.hpp' in headers


def missing(search):
    return [name for name in headers if not any((directory / name).is_file()
            for directory in [body.parent, *search])]


before = missing(includes)
assert 'scalar.hpp' in before
sibling = root / 'kernels/hip/qwen_flash'
assert sibling not in includes and sibling.is_dir()
assert not missing([*includes, sibling])
out = dict(passed=True, GPU_used=False, actual_failed_compile_database_reused=True,
    original_missing_headers=before, adding_only_canonical_sibling_directory_resolves_all_literal_headers=True,
    generated_body_SHA256_unchanged=True, actual_HIP_compilation=False,
    actual_CMake_execution=False, source_headers=headers,
    actual_compile_database_sha256=hashlib.sha256((root / 'build/runtime/compile_commands.json').read_bytes()).hexdigest())
(H / 'header-resolution-regression.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out))
