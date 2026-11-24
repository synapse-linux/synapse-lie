# SPDX-License-Identifier: MIT
"""Export the private coefficient source and immutable native image; no remote action."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import tarfile

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
O = E / 'r749-ssm-cu-mode-build-r2'
W = H / 'package-inputs'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
read = lambda p: json.loads(Path(p).read_bytes())
assert not (H / 'workspace-inputs.json').exists()
for name in ('build-controller.py', 'build-controller-base.py', 'build-case.py', 'owned-build-helpers.py',
             'helper-preservation.json', 'launch-build.py', 'drive-build.py', 'collect-build.py',
             'external-build-check.py', 'test-build-method.py'):
    text = (O / name).read_text().replace('lie-ssm-cu-mode-build-20261105-r749',
        'lie-hc-next-weights-build-20261106-r766').replace('synapse-lie.ssm-cu-mode-build.v1',
        'synapse-lie.hc-next-weights-build.v1').replace('workspace/build-ssm.py', 'workspace/build-hc.py')
    (H / name).write_text(text)
    if name.endswith('.py'): ast.parse(text)
paths = set(R.glob('include/**/*.h'))
for pattern in ('*.py', '*.h', '*.hpp', '*.inc', 'test-hc*.cpp', 'test-hc*.c'):
    paths.update((R / 'tools/qualification').glob(pattern))
for name in ('hc-next-weights-probe.hip', 'hc_next_weights/CMakeLists.txt'):
    paths.add(R / 'tools/qualification' / name)
for pattern in ('*.h', '*.hpp', '*.inc'):
    paths.update((R / 'kernels/hip/qwen_flash').glob(pattern))
for name in ('test_hc_moe_wave_scale_entry.cpp', 'test_hc_moe_wave_scale_graph.cpp'):
    paths.add(R / 'tests' / name)
for p in sorted(paths):
    assert p.is_file() and not p.is_symlink()
    target = W / p.relative_to(R)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(p, target)
assets = W / 'retained'
assets.mkdir()
record = E / 'r765-hc-next-weights-preparation/native-read.stdout.json'
native = read(record)
p757 = read(E / 'r757-q8-cu-normal-build-r6/masked-build-plan.json')
image = E / 'r757-q8-cu-normal-build-r6' / p757['label'] / 'independent-captured/co03.hsaco'
assert sha(image) == native['image_sha256'] and native['passed'] and not native['GPU_work_started']
shutil.copyfile(record, assets / 'native-record.json')
shutil.copyfile(image, assets / 'native.hsaco')
inputs = {str(p.relative_to(W)): sha(p) for p in sorted(W.rglob('*')) if p.is_file()}
contract = dict(schema='lie.hc-next-weights-build-inputs.v1', input_sha256=inputs,
    reference_record=dict(path='retained/native-record.json', sha256=sha(record)),
    reference_image=dict(path='retained/native.hsaco', sha256=sha(image)),
    native_function_sha256='c12d82af62cad517509788334f1b9ad5887dbf79c61f7795b3167387abee187b',
    source_axis='Same original F32 next-coefficient raw b128 addressing', native_control_copy_required_exact=True,
    no_model_payload_access=True, original_normal_archives_unchanged=True, new_precision_conversion=False)
(W / 'input-contract.json').write_text(json.dumps(contract, indent=2) + '\n')
inventory = {str(p.relative_to(W)): dict(bytes=p.stat().st_size, sha256=sha(p))
    for p in sorted(W.rglob('*')) if p.is_file()}
assert 0 < len(inventory) < 20000
(H / 'workspace-inputs.json').write_text(json.dumps(inventory, indent=2) + '\n')
with tarfile.open(H / 'workspace.tar.gz', 'w:gz') as archive:
    for name in inventory: archive.add(W / name, arcname=name, recursive=False)
out = dict(passed=True, GPU_work_started=False, native_control_copy_required_exact=True,
    native_numerical_recompile_planned=True, inputs=len(inventory),
    archive_sha256=sha(H / 'workspace.tar.gz'), manifest_sha256=sha(H / 'workspace-inputs.json'),
    stage_unpacked_bytes=sum(x['bytes'] for x in inventory.values()), model_payload_access=False,
    actual_HIP_build=False)
(H / 'workspace-export.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out))
