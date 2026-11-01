# SPDX-License-Identifier: MIT
"""Bind the host fixture to the exact two already-audited numerical modules."""
import hashlib
import json
from pathlib import Path
import sys

H = Path(__file__).resolve().parent
R = H.parents[2]
P = H.parent / 'r716-hc-up-subwave-preparation'
sys.path.insert(0, str(R / 'tools/qualification'))
from amdgpu_function_isa import function_extent
from hip_codeobjects import verify_expected_codeobjects


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


read = lambda path: json.loads(path.read_bytes())
build, audit, imported = read(H / 'build.json'), read(P / 'static-audit.json'), read(P / 'imported-control-audit.json')
assert build['passed'] and not build['numerical_objects_recompiled'] and imported['full_native_image_exact']
assert read(H / 'reader-v3/thermal/result.json')['exit_code'] == 0
for name, digest in build['source_sha256'].items():
    assert sha(R / name) == digest, name
for name, digest in read(H / 'reader-v3/sources.json').items():
    assert sha(R / name) == digest, name
for pin in [build['binary'], *build['imported_numerical_objects'].values()]:
    assert sha(R / pin['path']) == pin['sha256']
functions = []
symbols = [[None, None], [None, None]]
for row in audit['native_controls']:
    witness = int('ILb1E' in row['symbol'])
    symbols[0][witness] = row['symbol']
    functions.append(dict(role='parent', path=str(R / imported['images']['native']['path']),
        symbol=row['symbol'], function_sha256=row['selected_sha256']))
for witness in (0, 1):
    row = audit['ISA']['candidate-' + ('witness' if witness else 'normal')]['ISA']
    symbols[1][witness] = row['symbol']
    functions.append(dict(role='candidate', path=str(R / imported['images']['candidate']['path']),
        symbol=row['symbol'], function_sha256=row['code_sha256']))
roles = {row['role']: {key: row[key] for key in ('path', 'symbol', 'function_sha256')}
         for row in functions if 'ILb0E' in row['symbol']}
embedded = verify_expected_codeobjects(R / build['binary']['path'], H / 'binary-images', roles)
for row in functions:
    _, size, body = function_extent(Path(row['path']), row['symbol'])
    assert hashlib.sha256(body).hexdigest() == row['function_sha256']
    row['function_bytes'] = size
    row['path'] = str(Path(row['path']).relative_to(R))
record = dict(passed=True, GPU_used=False, model_inference=False,
    original_selected_native_object=True, numerical_objects_recompiled=False,
    complete_embedded_images=embedded, complete_function_digests=functions,
    graph_symbols=symbols, loaded_images={role: dict(bytes=(R / roles[role]['path']).stat().st_size,
        sha256=sha(R / roles[role]['path'])) for role in roles},
    binary=build['binary'], actual_GPU_numerics=False, performance_assessed=False,
    source_sha256=build['source_sha256'] | read(H / 'reader-v3/sources.json') |
        {str(Path(__file__).relative_to(R)): sha(Path(__file__))}, future_grant=False)
(H / 'binary-audit.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(dict(passed=True, exact_embedded_images=len(embedded), exact_functions=len(functions), GPU_used=False)))
