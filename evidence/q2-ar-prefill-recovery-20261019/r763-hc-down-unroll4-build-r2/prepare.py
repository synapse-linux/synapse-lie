# SPDX-License-Identifier: MIT
"""Export only owned HC sources and pinned executable assets, without SSH/GPU work."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
E = H.parent
OLD = E / 'r749-ssm-cu-mode-build-r2'
W = H / 'package-inputs'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_bytes())
assert not (H / 'workspace-inputs.json').exists()
old_label, label = 'lie-ssm-cu-mode-build-20261105-r749', 'lie-hc-down-unroll4-build-20261105-r763'
for name in ('build-controller.py', 'build-controller-base.py', 'build-case.py',
             'owned-build-helpers.py', 'helper-preservation.json', 'launch-build.py',
             'drive-build.py', 'collect-build.py', 'external-build-check.py', 'test-build-method.py'):
    source = (OLD / name).read_text()
    source = source.replace(old_label, label).replace('synapse-lie.ssm-cu-mode-build.v1',
        'synapse-lie.hc-down-unroll4-build.v1').replace('workspace/build-ssm.py', 'workspace/build-hc.py')
    (H / name).write_text(source)
    if name.endswith('.py'):
        ast.parse(source)
controller_tree = ast.parse((H / 'build-controller.py').read_text())
embedded = next(ast.literal_eval(n.value) for n in controller_tree.body
    if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'HELPER_SOURCE' for t in n.targets))
assert embedded == (H / 'owned-build-helpers.py').read_text()

# Broad enough for the retained full readers/headers, restricted to first-party
# qualification text and the HC numerical include family. No vendor/workspace export.
paths = set(ROOT.glob('include/**/*.h'))
for pattern in ('*.py', '*.h', '*.hpp', '*.inc', 'test-hc*.cpp', 'test-hc*.c', 'hc-down-*.cpp'):
    paths.update((ROOT / 'tools/qualification').glob(pattern))
for name in ('hc-down-unroll4-probe.hip', 'capture-loaded-main.cpp',
             'hc_down_unroll4/CMakeLists.txt', 'hc_down_unroll4_component/CMakeLists.txt'):
    paths.add(ROOT / 'tools/qualification' / name)
for pattern in ('*.h', '*.hpp', '*.inc', 'hc_down_f16.hip', 'hc_down_fixed_surface.hip'):
    paths.update((ROOT / 'kernels/hip/qwen_flash').glob(pattern))
for name in ('qwen_hc.c', 'qwen_hc_state.c', 'qwen_token_ops.c'):
    paths.add(ROOT / 'src/models' / name)
for source in sorted(paths):
    assert source.is_file() and not source.is_symlink()
    name = source.relative_to(ROOT)
    assert not any(p in ('.git', '.agents', '.codex', '.aws') for p in name.parts)
    target = W / name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)

assets = W / 'retained'
assets.mkdir()
native = ROOT / 'build/attention-tagged-normal-r718/libgufo_qwen38_flash_next.a'
assert sha(native) == 'd5cb873bd9271ec9bd8686f96ef23639c4489161e0756d02daeac450dd32667d'
shutil.copyfile(native, assets / 'native.a')
ref = E / 'r759-current-prefill-costs/current-hc-ISA-binding.json'
record = read(ref)
image = ROOT / record['current_normal_module']
assert sha(image) == record['current_normal_full_module_sha256']
shutil.copyfile(image, assets / 'native-fixed.hsaco')
shutil.copyfile(ref, assets / 'native-record.json')
fallback = subprocess.check_output(['/usr/bin/ar', 'p', str(native), 'hc_down_f16.hip.o'])
inputs = {str(x.relative_to(W)): sha(x) for x in sorted(W.rglob('*')) if x.is_file()}
contract = dict(schema='synapse-lie.hc-down-unroll4-build-inputs.v1', input_sha256=inputs,
    native_archive=dict(path='retained/native.a', sha256=sha(native)),
    fallback_object_sha256=hashlib.sha256(fallback).hexdigest(),
    reference_record=dict(path='retained/native-record.json', sha256=sha(ref)),
    reference_image=dict(path='retained/native-fixed.hsaco', sha256=sha(image)),
    native_function_sha256=record['function_sha256'], numerical_source_axis='K16 unroll hint 2 to 4',
    control_copy_recompiled_and_required_exact=True, original_native_archive_immutable=True,
    payload_alignment=256, model_pointer_alignment_measured=False,
    full_array_FP64_guard_graph_and_timing_oracles_preserved=True, GPU_work_started=False)
(W / 'input-contract.json').write_text(json.dumps(contract, indent=2) + '\n')
inventory = {str(x.relative_to(W)): dict(bytes=x.stat().st_size, sha256=sha(x))
    for x in sorted(W.rglob('*')) if x.is_file()}
assert len(inventory) < 20000 and sum(x['bytes'] for x in inventory.values()) < 128 * 1024**2
(H / 'workspace-inputs.json').write_text(json.dumps(inventory, indent=2) + '\n')
with tarfile.open(H / 'workspace.tar.gz', 'w:gz') as archive:
    for name in inventory:
        archive.add(W / name, arcname=name, recursive=False)
out = dict(passed=True, GPU_work_started=False, model_payload_access=False,
    native_numerical_recompile_planned=True, native_control_copy_required_exact=True,
    inputs=len(inventory), unpacked_bytes=sum(x['bytes'] for x in inventory.values()),
    archive_sha256=sha(H / 'workspace.tar.gz'), manifest_sha256=sha(H / 'workspace-inputs.json'),
    original_native_archive_sha256=sha(native), runtime_frozen=False)
(H / 'workspace-export.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out))
