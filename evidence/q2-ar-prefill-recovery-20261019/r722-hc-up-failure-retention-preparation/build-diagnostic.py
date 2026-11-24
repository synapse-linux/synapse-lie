# SPDX-License-Identifier: MIT
"""Compile only the diagnostic host TU; import both unchanged numerical objects."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

W = Path(__file__).resolve().parent
read = lambda path: json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


assert all(os.environ.get(key) == '-1' for key in ('HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
p = read(W / 'contract.json')
for name, digest in p['input_sha256'].items():
    assert sha(W / name) == digest, name
definitions = ['-D' + name + '="' + symbol + '"' for name, symbol in p['graph_definitions'].items()]
commands = [
    ['/usr/bin/c++', '-D__HIP_PLATFORM_AMD__=1', *definitions,
     '-I' + str(W), '-I/opt/rocm/include', '-std=c++20', '-O2', '-g',
     '-fno-fast-math', '-ffp-contract=off', '-Wformat', '-Werror=format',
     '-c', str(W / 'fixture.cpp'), '-o', str(W / 'fixture.o')],
    ['/usr/bin/c++', '-no-pie', '-Wl,--wrap=main', str(W / 'fixture.o'),
     str(W / 'entry.o'), str(W / 'capture.o'), str(W / 'native.o'), str(W / 'candidate.o'),
     '-L/opt/rocm/lib', '-Wl,-rpath,/opt/rocm/lib', '-lz', '-ldl', '-lamdhip64', '-lhsa-runtime64',
     '-o', str(W / 'fixture')],
    [str(W / 'fixture'), '--build-info'],
]
rows = []
for index, argv in enumerate(commands):
    with (W / f'command-{index}.stdout').open('xb') as output, (W / f'command-{index}.stderr').open('xb') as error:
        child = subprocess.run(argv, cwd=W, stdout=output, stderr=error, timeout=180)
    rows.append(dict(argv=argv, actual_exit_code=child.returncode))
    (W / 'commands.json').write_text(json.dumps(rows, indent=2) + '\n')
    if child.returncode:
        raise SystemExit(child.returncode)
assert read(W / 'command-2.stdout') == p['expected_build_info']
sys.path.insert(0, str(W))
from hip_codeobjects import extract_codeobjects
images = extract_codeobjects(W / 'fixture', W / 'numerical-images')
expected = Counter(p['expected_image_sha256'].values())
assert len(images) == 2 and Counter(sha(path) for path in images) == expected
for name, digest in p['input_sha256'].items():
    assert sha(W / name) == digest, name
result = dict(passed=True, GPU_used=False, GPU_masked=True, model_inference=False,
              host_translation_units_compiled=1, numerical_translation_units_compiled=0,
              numerical_objects_unchanged=True, complete_embedded_images_exact=True,
              binary=dict(path='fixture', sha256=sha(W / 'fixture')),
              complete_images=[dict(path=str(path.relative_to(W)), sha256=sha(path)) for path in images],
              graph_definitions=p['graph_definitions'], input_sha256=p['input_sha256'],
              actual_GPU_numerics=False, actual_operator_timing=False,
              normal_default_changed=False, future_grant=False)
(W / 'build-receipt.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result), flush=True)
