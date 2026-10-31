# SPDX-License-Identifier: MIT
"""Retain exact compact preparation evidence, excluding binary/build payloads."""
import base64
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


assert read(H / 'preparation-verification.json')['passed']
records = []
omitted = []
seen = set()
skip = {'retained-text-inventory.json', 'stage-paths.json', 'retention-check.json'}
allowed = {'.py', '.cmake', '.c', '.cpp', '.hpp', '.h', '.inc', '.json', '.jsonl', '.log', '.txt', '.xml', '.sha256'}
for path in sorted(H.rglob('*')):
    if not path.is_file() or path.is_symlink() or path.name in skip or '__pycache__' in path.parts:
        continue
    parts = path.relative_to(H).parts
    if any(p.startswith('retention-') for p in parts[:-1]):
        continue
    # The source, generated-command and configure result prove the binding.
    # Compiler detection support and cache internals stay local, not in Git.
    if 'CMakeFiles' in parts or path.name in {'CMakeCache.txt', 'cmake_install.cmake'}:
        continue
    if path.suffix not in allowed or path.stat().st_size > 524288:
        omitted.append(dict(path=str(path.relative_to(R)), sha256=sha(path), bytes=path.stat().st_size))
        continue
    raw = path.read_bytes()
    text = raw.decode('utf-8')
    target = path
    if b'\r' in raw or text.endswith('\n\n') or any(line.rstrip(' \t') != line for line in text.splitlines()):
        target = path.with_name(path.name + '.raw.json')
        if target.exists():
            assert base64.b64decode(read(target)['base64'], validate=True) == raw
        else:
            target.write_text(json.dumps(dict(schema='lie.exact-text-bytes.v1',
                source=str(path.relative_to(R)), sha256=hashlib.sha256(raw).hexdigest(),
                bytes=len(raw), base64=base64.b64encode(raw).decode()), indent=2) + '\n')
    name = str(target.relative_to(R))
    if name in seen:
        continue
    seen.add(name)
    records.append(dict(source=str(path.relative_to(R)), path=name, wrapped=target != path,
        source_sha256=hashlib.sha256(raw).hexdigest(), stored_sha256=sha(target), bytes=len(raw)))
for record in records:
    path = R / record['path']
    assert sha(path) == record['stored_sha256']
    raw = base64.b64decode(read(path)['base64'], validate=True) if record['wrapped'] else path.read_bytes()
    assert len(raw) == record['bytes'] and hashlib.sha256(raw).hexdigest() == record['source_sha256']
inventory = H / 'retained-text-inventory.json'
inventory.write_text(json.dumps(dict(passed=True, exact_text=records, local_binary_or_large_payloads=omitted,
    original_bytes_unchanged=True, raw_GPU_images_added_to_Git=False), indent=2) + '\n')
sources = ['CMakeLists.txt', 'adapters/gufo-state/qwen-hc-up-panel-model-candidate-edits.json',
    'adapters/hip/qwen-hc-up-panel-model.inc', 'adapters/hip/qwen-hc-up-panel-executor.inc',
    'cmake/gufo-runtime/CMakeLists.txt', 'cmake/provider/Source.cmake', 'cmake/qwen-matrix.cmake',
    'cmake/qwen-hc-up-panel-delivery.cmake', 'include/lie/qwen_hc_up_panel_model.h',
    'src/models/qwen_hc_up_panel_model.c', 'tests/test_qwen_hc_up_panel_model.c',
    'tests/test_qwen_hc_up_panel_adapter.cpp', 'tests/qwen_hc_up_panel_delivery_policy.cmake',
    'tests/test_hc_up_panel_build_binding.py', 'tools/qualification/hc_up_panel_model/CMakeLists.txt',
    'third_party/gufo/qwen-hc-up-panel-delivery.json', 'README.md', 'docs/PROGRESS.md',
    'docs/reference/ABI.md', 'docs/reference/STATE.md',
    'docs/development/REFACTORING-ROADMAP-2026-10-14.md',
    'docs/development/validation/qwen-hc-up-panel-normal-preparation-r648-2026-10-31.json',
    'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-UP-PANEL-NORMAL-PREPARATION-R648.md',
    'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/LATEST-EXPERIMENT-TESTS.md',
    'evidence/q2-ar-prefill-recovery-20261019/CURRENT.json']
paths = sorted({r['path'] for r in records} | set(sources) | {str(inventory.relative_to(R))})
assert all((R / p).is_file() for p in paths)
(H / 'stage-paths.json').write_text(json.dumps(paths, indent=2) + '\n')
Path('/tmp/lie-r648-stage-paths').write_bytes(b''.join(p.encode() + b'\0' for p in paths))
print(json.dumps(dict(passed=True, stage_paths=len(paths), exact_text_files=len(records), binary_staged=False)))
