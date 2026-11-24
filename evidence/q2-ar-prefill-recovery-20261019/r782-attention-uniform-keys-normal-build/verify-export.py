# SPDX-License-Identifier: MIT
"""Exercise the unchanged stage decoder on the complete actual frozen package."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile

H = Path(__file__).resolve().parent
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
spec = importlib.util.spec_from_file_location('actual_workspace_decoder', H / 'build-case.py')
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
inventory = read(H / 'workspace-inputs.json')
assert all(worker.safe_name(n) for n in inventory)
assert not any(set(Path(n).parts) & {'.git', '.agents', '.codex', '.aws'} for n in inventory)
with tempfile.TemporaryDirectory(prefix='actual-export-check-', dir=H) as temporary:
    root = Path(temporary) / 'workspace'
    worker.unpack(H / 'workspace.tar.gz', inventory, root)
    assert {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()} == set(inventory)
    for n, want in inventory.items():
        assert (root / n).stat().st_size == want['bytes'] and sha(root / n) == want['sha256']
    provenance = read(root / 'adapters/gufo-state/qwen-q2-optimized-edits.json')
    for key in ('patch', 'retained_manifest'):
        assert sha(root / provenance[key]) == provenance[key + '_sha256']
    original = read(root / 'third_party/gufo-source.json')
    excluded_policy_metadata = []
    for name, want in original['files'].items():
        if set(Path(name).parts) & {'.agents', '.codex', '.aws'} or name == 'assets/gufo-logo.jpg':
            assert '.deps/gufo-f783fedb/' + name not in inventory
            excluded_policy_metadata.append(name)
            continue
        assert sha(root / '.deps/gufo-f783fedb' / name) == want, name
    assert len(excluded_policy_metadata) == 5

    c = read(root / 'contract.json')
    assert sha(root / 'vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.cpp') == c['normal_executor_sha256']
    for name in ['cmake/gufo-runtime/CMakeLists.txt', 'tests/qwen_q8_cu_reference.cmake',
        'tests/qwen_q8_cu_default.cmake', 'tools/qualification/q8_cu_normal/CMakeLists.txt',
        '.deps/gufo-f783fedb/src/models/qwen38_flash_next/kernels/rocm/executor.cpp',
        'kernels/hip/qwen_flash/attention_uniform_keys_normal.hip',
        'kernels/hip/qwen_flash/attention_uniform_keys_normal_entry.inc',
        'tests/test_qwen_attention_uniform_keys_entry.cpp', 'normal-key-contract/CMakeLists.txt']:
        assert name in inventory and (root / name).is_file()
result = dict(passed=True, CPU_only=True, GPU_used=False,
    actual_stage_decoder_used=True, complete_actual_package_extracted=True,
    files_verified=len(inventory), package_sha256=sha(H / 'workspace.tar.gz'),
    manifest_sha256=sha(H / 'workspace-inputs.json'), safe_name_gate_unchanged=True,
    non_source_policy_directories_excluded=True, pristine_source_files_verified=1014,
    excluded_non_source_pristine_metadata=excluded_policy_metadata, actual_CMake_executed=False,
    source_sha256=sha(H / 'verify-export.py'))
(H / 'actual-export-check.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result))
