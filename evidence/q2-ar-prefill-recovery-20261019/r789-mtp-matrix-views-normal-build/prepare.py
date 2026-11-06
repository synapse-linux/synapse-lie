# SPDX-License-Identifier: MIT
"""Package one source-correct normal host relink, with retained numerical bits."""
import ast
import hashlib
import io
import json
from pathlib import Path
import shutil
import tarfile

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
E = H.parent
OLD = E / 'r784-attention-uniform-keys-normal-build-r3'
PARENT = E / 'r757-q8-cu-normal-build-r6'
LABEL = 'lie-mtp-matrix-views-normal-build-20261106-r789'
SCHEMA = 'synapse-lie.mtp-matrix-views-normal-build.v1'
read = lambda path: json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


assert read(E / 'r788-mtp-matrix-view-recovery/host-checks.json')['passed']
parent_plan = read(PARENT / 'masked-build-plan.json')
local_parent = PARENT / parent_plan['label'] / 'workspace'
receipt_path = local_parent / 'build-receipt.json'
receipt, prior_contract = read(receipt_path), read(local_parent / 'contract.json')
remote_parent = '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/' + parent_plan['label'] + '/workspace'
assert receipt['passed'] and receipt['actual_CTests'] == 26
expected = (local_parent / 'canonical-executor.cpp').read_text()
assert expected.count('auto kv = l.attn_qkv;') == 1
expected = expected.replace('auto kv = l.attn_qkv;',
                            'auto kv = lie_gufo::unbound_matrix_view(l.attn_qkv);')
assert expected.count('DeviceTensor view = model_->output();') == 2
expected = expected.replace('DeviceTensor view = model_->output();',
    'DeviceTensor view = lie_gufo::unbound_matrix_view(model_->output());')
line = '  view.lie_matrix_plan[0] = view.lie_matrix_plan[1] = UINT16_MAX;\n'
assert expected.count(line) == 2
expected = expected.replace(line, '')
assert hashlib.sha256(expected.encode()).hexdigest() == read(E / 'r788-mtp-matrix-view-recovery/composition-proof.json')['candidate_executor_sha256']
pins = {row['path']: row for row in prior_contract['retained_link_inputs']}
for pin in receipt['archives'].values():
    path = local_parent / pin['path']
    assert sha(path) == pin['sha256']
    remote = remote_parent + '/' + pin['path']
    pins[remote] = dict(path=remote, bytes=path.stat().st_size, sha256=sha(path))
for name, local in [('build-receipt.json', receipt_path),
                    ('vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.cpp',
                     local_parent / 'vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.cpp')]:
    remote = remote_parent + '/' + name
    pins[remote] = dict(path=remote, bytes=local.stat().st_size, sha256=sha(local))
controller = (OLD / 'build-controller.py').read_text()
controller = controller.replace('lie-attention-uniform-keys-normal-build-20261106-r784', LABEL)
controller = controller.replace('synapse-lie.attention-uniform-keys-normal-build.v1', SCHEMA)
tree = ast.parse(controller)
node = next(n for n in tree.body if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == 'INSTALLED' for t in n.targets))
installed = sorted(set(ast.literal_eval(node.value)) | set(pins))
lines = controller.splitlines(keepends=True)
lines[node.lineno - 1:node.end_lineno] = ['INSTALLED = ' + repr(installed) + '\n']
(H / 'build-controller.py').write_text(''.join(lines))
for name in ('owned-build-helpers.py', 'build-case.py', 'launch-build.py', 'drive-build.py', 'collect-build.py'):
    shutil.copyfile(OLD / name, H / name)
source = (OLD / 'external-build-check.py').read_text()
assert source.count('lie-attention-uniform-keys-normal-build-20261106-r784') == 1
(H / 'external-build-check.py').write_text(source.replace('lie-attention-uniform-keys-normal-build-20261106-r784', LABEL))
mapping = {}


def tree_inputs(directory, prefix):
    for path in directory.rglob('*'):
        rel = path.relative_to(directory)
        if set(rel.parts) & {'.git', '.agents', '.codex', '.aws', '__pycache__', '.venv', 'node_modules'}:
            continue
        if path.is_file() and not path.is_symlink() and path.suffix not in {
            '.pyc', '.o', '.a', '.so', '.hsaco', '.png', '.jpg', '.gif', '.pdf', '.gz', '.zst', '.bin'}:
            assert path.stat().st_size <= 32 * 1024**2
            mapping[str(Path(prefix) / rel)] = path


for name in ('cmake', 'include', 'src', 'adapters', 'kernels', 'tests', 'tools/qualification', 'patches'):
    tree_inputs(ROOT / name, name)
for path in (ROOT / 'third_party').glob('*.json'):
    mapping[str(path.relative_to(ROOT))] = path
for name in ('third_party/gufo', 'third_party/ryu', '.deps/gufo-f783fedb'):
    tree_inputs(ROOT / name, name)
tree_inputs(PARENT / 'package-inputs/vendor-selected', 'vendor-selected')
for name in ('LICENSE', 'CMakeLists.txt', 'third_party/gufo-NOTICE', 'config/q2-prefill-chunks-source.json'):
    mapping[name] = ROOT / name
mapping['build-normal.py'] = H / 'build-normal.py'
mapping['host-contracts/CMakeLists.txt'] = H / 'host-contracts.CMakeLists.txt'
mapping['parent-build-receipt.json'] = receipt_path
contract = dict(parent_workspace=remote_parent,
    parent_archive_path=remote_parent + '/' + receipt['archives']['model']['path'],
    original_executor_path=remote_parent + '/vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.cpp',
    expected_executor_sha256=hashlib.sha256(expected.encode()).hexdigest(),
    original_executor_sha256=sha(local_parent / 'canonical-executor.cpp'),
    parent_build_receipt_sha256=sha(receipt_path), retained_link_inputs=list(pins.values()),
    expected_image_sha256=receipt['parent_image_sha256'] + [receipt['normal_CU_image_sha256']],
    parent_shared_fatbin_sha256=receipt['shared_fatbin_sha256'],
    original_GPU_image_count=39, numerical_TUs_recompiled=0, host_executor_recompiled=True,
    source_sha256={name: sha(path) for name, path in mapping.items()},
    source_policy='Three copied-view metadata sites only; original numerical bytes/objects, C17 observer decisions and strict parent identity stay unchanged.',
    GPU_used=False, model_runtime_qualified=False, normal_artifact_promoted=False)
assert len(contract['expected_image_sha256']) == 39
package = H / 'package-inputs'
package.mkdir(exist_ok=False)
for name, path in sorted(mapping.items()):
    target = package / name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, target)
target = package / 'vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.cpp'
target.write_text(expected)
contract['source_sha256'][str(target.relative_to(package))] = sha(target)
(package / 'contract.json').write_text(json.dumps(contract, indent=2) + '\n')
(H / 'contract.json').write_bytes((package / 'contract.json').read_bytes())
inventory = {str(path.relative_to(package)): dict(bytes=path.stat().st_size, sha256=sha(path))
             for path in sorted(package.rglob('*')) if path.is_file()}
assert len(inventory) < 20000 and sum(row['bytes'] for row in inventory.values()) < 256 * 1024**2
(H / 'workspace-inputs.json').write_text(json.dumps(inventory, indent=2) + '\n')
with tarfile.open(H / 'workspace.tar.gz', 'w:gz') as archive:
    for name, pin in inventory.items():
        info = tarfile.TarInfo(name)
        info.size, info.mode = pin['bytes'], 0o644
        archive.addfile(info, io.BytesIO((package / name).read_bytes()))
proof = dict(passed=True, GPU_used=False, source_files=len(inventory),
    input_bytes=sum(row['bytes'] for row in inventory.values()),
    archive_sha256=sha(H / 'workspace.tar.gz'), manifest_sha256=sha(H / 'workspace-inputs.json'),
    expected_executor_sha256=contract['expected_executor_sha256'], only_three_metadata_view_sites_changed=True,
    retained_link_inputs=len(pins), numerical_TUs_compiled=False, actual_normal_build=False, future_grant=False)
(H / 'workspace-export.json').write_text(json.dumps(proof, indent=2) + '\n')
print(json.dumps(proof))
