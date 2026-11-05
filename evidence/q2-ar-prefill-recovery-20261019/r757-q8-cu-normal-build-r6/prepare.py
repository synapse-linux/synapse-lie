# SPDX-License-Identifier: MIT
"""Freeze normal-source build inputs; import protected native linker artifacts."""
import ast
import hashlib
import io
import json
from pathlib import Path
import shutil
import tarfile

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
O = E / 'r749-ssm-cu-mode-build-r2'
N = E / 'r718-attention-tagged-normal-preparation'
LABEL = 'lie-q8-cu-normal-build-20261105-r757'
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert not (H / 'workspace-export.json').exists()
previous = read(E / 'r744-q8-cu-mode-model-build/contract.json')
pins = previous['retained_link_inputs']
prefix = previous['parent_workspace']
for row in pins:
    local = R / row['path'].removeprefix(prefix + '/')
    assert local.stat().st_size == row['bytes'] and sha(local) == row['sha256']
controller = (O / 'build-controller.py').read_text().replace(
    'lie-ssm-cu-mode-build-20261105-r749', LABEL).replace(
    'synapse-lie.ssm-cu-mode-build.v1', 'synapse-lie.q8-cu-normal-build.v1')
node = next(n for n in ast.parse(controller).body if isinstance(n, ast.Assign)
    and any(isinstance(t, ast.Name) and t.id == 'INSTALLED' for t in n.targets))
installed = ast.literal_eval(node.value) + [row['path'] for row in pins]
assert len(set(installed)) == len(installed)
lines = controller.splitlines(keepends=True)
lines[node.lineno - 1:node.end_lineno] = ['INSTALLED = ' + repr(installed) + '\n']
(H / 'build-controller.py').write_text(''.join(lines))
for n in ('owned-build-helpers.py', 'helper-preservation.json', 'build-controller-base.py',
          'test-build-method.py', 'launch-build.py', 'drive-build.py', 'collect-build.py'):
    shutil.copyfile(O / n, H / n)
(H / 'build-case.py').write_text((O / 'build-case.py').read_text().replace('build-ssm.py', 'build-normal.py'))
(H / 'external-build-check.py').write_text((O / 'external-build-check.py').read_text().replace(
    'lie-ssm-cu-mode-build-20261105-r749', LABEL))
mapping = {}


def source_tree(directory, prefix=None):
    directory = directory.resolve()
    for path in directory.rglob('*'):
        relative = path.relative_to(directory)
        if any(part in {'.git', '.agents', '.codex', '.aws', '__pycache__', '.venv', 'node_modules'} for part in relative.parts):
            continue
        if path.is_file() and not path.is_symlink() and path.suffix not in {
            '.pyc', '.o', '.a', '.so', '.hsaco', '.png', '.jpg', '.gif', '.pdf', '.gz', '.zst', '.bin'}:
            assert path.stat().st_size <= 32 * 1024**2
            mapping[str(Path(prefix) / relative) if prefix else str(path.relative_to(R))] = path


for name in ('cmake', 'include', 'src', 'adapters', 'kernels', 'tests', 'tools/qualification', 'patches'):
    source_tree(R / name)
for p in (R / 'third_party').glob('*.json'): mapping[str(p.relative_to(R))] = p
source_tree(R / 'third_party/gufo', 'third_party/gufo')
source_tree(R / 'third_party/ryu', 'third_party/ryu')
mapping['LICENSE'] = R / 'LICENSE'
mapping['CMakeLists.txt'] = R / 'CMakeLists.txt'
mapping['third_party/gufo-NOTICE'] = R / 'third_party/gufo-NOTICE'
source_tree(R / '.deps/gufo-f783fedb', '.deps/gufo-f783fedb')
source_tree(N / 'remote-build/workspace/build/attention-tagged-normal-r718/source', 'vendor-selected')
normal = E / 'r751-q8-cu-normal-preparation/normal-executor.cpp'
projected = read(E / 'r751-q8-cu-normal-preparation/source-projection.json')
assert projected['passed'] and sha(normal) == projected['candidate_source_sha256']
mapping['vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.cpp'] = normal
mapping['config/q2-prefill-chunks-source.json'] = R / 'config/q2-prefill-chunks-source.json'
mapping['build-normal.py'] = H / 'build-normal.py'
mapping['parent-build-receipt.json'] = N / 'build-receipt.json'
qp = read(E / 'r742-q8-cu-mode-build/masked-build-plan.json')
q = read(E / 'r742-q8-cu-mode-build' / qp['label'] / 'workspace/build-receipt.json')
qualified = q['corrected_static_audit']['objects']['candidate']['target']
contract = dict(parent_workspace=prefix, retained_link_inputs=pins,
    parent_image_sha256=previous['parent_image_sha256'],
    normal_executor_sha256=sha(normal), candidate_symbol=previous['candidate_symbol'],
    qualified_CU_metadata=qualified['full_metadata'],
    qualified_CU_function_bytes=qualified['byte_size'],
    qualified_CU_function_sha256=qualified['code_sha256'],
    original_model_qualification='R746 exact original-model2K..256K',
    native_numerical_recompile_planned=False, one_CU_TU_recompile_planned=True,
    source_sha256={n: sha(p) for n, p in mapping.items()})
package = H / 'package-inputs'
package.mkdir(exist_ok=False)
for name, path in sorted(mapping.items()):
    target = package / name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, target)
(package / 'contract.json').write_text(json.dumps(contract, indent=2) + '\n')
(H / 'contract.json').write_bytes((package / 'contract.json').read_bytes())
inventory = {str(p.relative_to(package)): dict(bytes=p.stat().st_size, sha256=sha(p))
    for p in sorted(package.rglob('*')) if p.is_file()}
assert len(inventory) < 20000 and sum(v['bytes'] for v in inventory.values()) < 256 * 1024**2
(H / 'workspace-inputs.json').write_text(json.dumps(inventory, indent=2) + '\n')
with tarfile.open(H / 'workspace.tar.gz', 'w:gz') as archive:
    for name, pin in inventory.items():
        info = tarfile.TarInfo(name)
        info.size, info.mode = pin['bytes'], 0o644
        archive.addfile(info, io.BytesIO((package / name).read_bytes()))
(H / 'workspace-export.json').write_text(json.dumps(dict(passed=True, GPU_used=False,
    archive_sha256=sha(H / 'workspace.tar.gz'), manifest_sha256=sha(H / 'workspace-inputs.json'),
    source_files=len(inventory), input_bytes=sum(p['bytes'] for p in inventory.values()),
    source_bytes_frozen=True, native_numerical_recompile_planned=False,
    one_CU_TU_recompile_planned=True, source_sha256=contract['source_sha256'],
    retained_link_inputs=len(pins), actual_HIP_compiled=False), indent=2) + '\n')
print(json.dumps(dict(passed=True, GPU_used=False, input_files=len(inventory),
    retained_link_inputs=len(pins), package_bytes=(H / 'workspace.tar.gz').stat().st_size)))
