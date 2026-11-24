# SPDX-License-Identifier: MIT
"""Prepare one exact normal-source build; no remote operation or GPU admission."""
import ast
import hashlib
import io
import json
from pathlib import Path
import shutil
import struct
import subprocess
import tarfile

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
E = H.parent
OLD = E / 'r779-attention-uniform-keys-model-build'
PARENT = E / 'r757-q8-cu-normal-build-r6'
LABEL = 'lie-attention-uniform-keys-normal-build-20261106-r784'
SCHEMA = 'synapse-lie.attention-uniform-keys-normal-build.v1'
read = lambda path: json.loads(Path(path).read_bytes())
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
assert not (H / 'workspace-export.json').exists()
model = E / 'r780-attention-uniform-keys-model256k'
assert read(model / 'finish-closed-result.json')['passed']
assert read(model / 'publication-verification.json')['passed']
assert read(model / 'result.json')['decision']['retain_for_normal_delivery']
local = E / 'r781-attention-uniform-keys-normal-preparation'
host = read(local / 'local-checks.json')
assert host['passed'] and len(host['actual_programs']) == 14
correction = read(E / 'r782-attention-uniform-keys-normal-build/include-path-correction.json')
assert correction['passed'] and correction['exact_inverse']
corrected_cmake = ROOT / 'cmake/qwen-attention-tagged-model.cmake'
assert sha(corrected_cmake) == correction['corrected_cmake_sha256']
old_include = '      "${root}/include" "${root}/kernels/hip" "${root}/tools/qualification" "${generated}")'
new_include = '      "${root}/include" "${root}/kernels/hip" "${root}/kernels/hip/qwen_flash"\n      "${root}/tools/qualification" "${generated}")'
assert corrected_cmake.read_text().count(new_include) == 1
inverse = corrected_cmake.read_bytes().replace(new_include.encode(), old_include.encode())
assert hashlib.sha256(inverse).hexdigest() == correction['previous_cmake_sha256']
for name, digest in host['source_sha256'].items():
    actual = hashlib.sha256(inverse).hexdigest() if name == 'cmake/qwen-attention-tagged-model.cmake' else sha(ROOT / name)
    assert actual == digest, name
(H / 'reused-host-checks.json').write_text(json.dumps(dict(passed=True,
    previous_checks_sha256=sha(local / 'local-checks.json'), actual_programs_reused=14,
    only_source_delta='canonical sibling header include directory',
    corrected_cmake_sha256=sha(corrected_cmake), old_cmake_exact_inverse=True,
    unaffected_host_sources_exact=True, no_new_host_execution_claim=True), indent=2) + '\n')
parent_plan = read(PARENT / 'masked-build-plan.json')
parent_workspace = PARENT / parent_plan['label'] / 'workspace'
receipt_path = parent_workspace / 'build-receipt.json'
receipt = read(receipt_path)
old_contract = read(OLD / 'contract.json')
assert sha(receipt_path) == old_contract['parent_build_receipt_sha256']
assert receipt['passed'] and read(PARENT / 'verification.json')['passed']
assert read(OLD / 'post-release-static-review.json')['passed']
for pin in receipt['archives'].values():
    assert sha(parent_workspace / pin['path']) == pin['sha256']

for name in ('build-controller-base.py', 'owned-build-helpers.py', 'helper-preservation.json',
             'launch-build.py', 'drive-build.py', 'collect-build.py', 'test-build-method.py'):
    shutil.copyfile(OLD / name, H / name)
controller = (OLD / 'build-controller.py').read_text().replace(
    'lie-attention-uniform-keys-model-build-20261106-r779', LABEL).replace(
    'synapse-lie.attention-uniform-keys-model-build.v1', SCHEMA)
(H / 'build-controller.py').write_text(controller)
installed_node = next(node for node in ast.parse(controller).body if isinstance(node, ast.Assign)
    and any(isinstance(target, ast.Name) and target.id == 'INSTALLED' for target in node.targets))
installed = set(ast.literal_eval(installed_node.value))
assert {pin['path'] for pin in old_contract['retained_link_inputs']}.issubset(installed)
(H / 'build-case.py').write_text((OLD / 'build-case.py').read_text().replace('build-model.py', 'build-normal.py'))
(H / 'external-build-check.py').write_text((OLD / 'external-build-check.py').read_text().replace(
    'lie-attention-uniform-keys-model-build-20261106-r779', LABEL))

qualified = E / 'r776-attention-uniform-keys-build-r2'
qp = read(qualified / 'masked-build-plan.json')
qw = qualified / qp['label'] / 'workspace'
qr = read(qw / 'build-receipt.json')
assert qr['passed'] and read(qualified / 'verification.json')['passed']
expected = qr['static_audit']['objects']['candidate']
image = qw / 'numerical-images/candidate/co00.hsaco'
assert sha(image) == expected['image_sha256'] == old_contract['candidate_image_sha256']
descriptor_record = read(model / 'descriptor-resource-check/result.json')
assert descriptor_record['passed'] and descriptor_record['objects']['candidate']['sha256'] == sha(image)
layout = descriptor_record['layout']
elf, = json.loads(subprocess.check_output(['llvm-readelf', '--elf-output-style=JSON', '--symbols', '--sections', image], text=True))
raw = image.read_bytes()
descriptors, functions = {}, {}
for phase, fn in expected['functions'].items():
    symbol, = [row['Symbol'] for row in elf['Symbols'] if row['Symbol']['Name']['Name'] == fn['full_metadata']['.symbol']]
    section, = [row['Section'] for row in elf['Sections'] if row['Section']['Index'] == symbol['Section']['Value']]
    offset = section['Offset'] + symbol['Value'] - section['Address']
    assert section['Offset'] <= offset < offset + 64 <= section['Offset'] + section['Size'] <= len(raw)
    descriptor = bytearray(raw[offset:offset + 64])
    assert symbol['Value'] + struct.unpack_from('<q', descriptor, layout['entry_offset'])[0] == fn['address']
    descriptor[layout['entry_offset']:layout['entry_offset'] + 8] = bytes(8)
    descriptors[phase] = descriptor.hex()
    functions[phase] = {key: fn[key] for key in ('symbol', 'byte_size', 'code_sha256', 'full_metadata')}

mapping = {}


def tree(directory, prefix):
    for path in directory.rglob('*'):
        rel = path.relative_to(directory)
        if set(rel.parts) & {'.git', '.agents', '.codex', '.aws', '__pycache__', '.venv', 'node_modules'}:
            continue
        if path.is_file() and not path.is_symlink() and path.suffix not in {'.pyc', '.o', '.a', '.so', '.hsaco', '.png', '.jpg', '.gif', '.pdf', '.gz', '.zst', '.bin'}:
            assert path.stat().st_size <= 32 * 1024**2
            mapping[str(Path(prefix) / rel)] = path


for name in ('cmake', 'include', 'src', 'adapters', 'kernels', 'tests', 'tools/qualification', 'patches'):
    tree(ROOT / name, name)
for path in (ROOT / 'third_party').glob('*.json'):
    mapping[str(path.relative_to(ROOT))] = path
tree(ROOT / 'third_party/gufo', 'third_party/gufo')
tree(ROOT / 'third_party/ryu', 'third_party/ryu')
tree(ROOT / '.deps/gufo-f783fedb', '.deps/gufo-f783fedb')
tree(PARENT / 'package-inputs/vendor-selected', 'vendor-selected')
for name in ('LICENSE', 'CMakeLists.txt', 'third_party/gufo-NOTICE', 'config/q2-prefill-chunks-source.json'):
    mapping[name] = ROOT / name
mapping['build-normal.py'] = H / 'build-normal.py'
mapping['normal-key-contract/CMakeLists.txt'] = H / 'normal-key-contract.CMakeLists.txt'
mapping['parent-build-receipt.json'] = receipt_path
executor = mapping['vendor-selected/src/models/qwen38_flash_next/kernels/rocm/executor.cpp']
parent_tagged = 'a24d01f5a6e3815c4daf35c9a6f866a434172dd327382aef368c768d9411ee66'
assert old_contract['parent_image_sha256'].count(parent_tagged) == 1
c = dict(parent_workspace=old_contract['parent_workspace'], parent_archive_path=old_contract['parent_archive_path'],
    retained_link_inputs=old_contract['retained_link_inputs'], parent_build_receipt_sha256=sha(receipt_path),
    parent_image_sha256=old_contract['parent_image_sha256'], replaced_parent_image_sha256=parent_tagged,
    normal_executor_sha256=sha(executor), qualified_functions=functions, descriptor_layout=layout,
    qualified_descriptor_without_entry_hex=descriptors, qualified_reference_image_sha256=sha(image),
    original_operator_qualification='R777', original_model_qualification='R780',
    native_numerical_recompile_planned=False, one_normal_numerical_TU_recompile_planned=True,
    executor_recompile_planned=False, C17_owner_recompile_planned=False,
    source_sha256={name: sha(path) for name, path in mapping.items()})
package = H / 'package-inputs'
package.mkdir(exist_ok=False)
for name, path in sorted(mapping.items()):
    target = package / name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, target)
(package / 'contract.json').write_text(json.dumps(c, indent=2) + '\n')
(H / 'contract.json').write_bytes((package / 'contract.json').read_bytes())
inventory = {str(path.relative_to(package)): dict(bytes=path.stat().st_size, sha256=sha(path))
             for path in sorted(package.rglob('*')) if path.is_file()}
assert len(inventory) < 20000 and sum(row['bytes'] for row in inventory.values()) < 256 * 1024**2
(H / 'workspace-inputs.json').write_text(json.dumps(inventory, indent=2) + '\n')
with tarfile.open(H / 'workspace.tar.gz', 'w:gz') as archive:
    for name, pin in inventory.items():
        info = tarfile.TarInfo(name);info.size = pin['bytes'];info.mode = 0o644
        archive.addfile(info, io.BytesIO((package / name).read_bytes()))
(H / 'workspace-export.json').write_text(json.dumps(dict(passed=True, GPU_used=False,
    native_control_copy_required_exact=True, one_normal_numerical_TU_recompile_planned=True,
    archive_sha256=sha(H / 'workspace.tar.gz'), manifest_sha256=sha(H / 'workspace-inputs.json'),
    source_files=len(inventory), input_bytes=sum(row['bytes'] for row in inventory.values()),
    source_sha256=c['source_sha256'], retained_link_inputs=len(c['retained_link_inputs']),
    actual_HIP_compiled=False, normal_artifact_promoted=False), indent=2) + '\n')
print(json.dumps(dict(passed=True, source_files=len(inventory), archive_bytes=(H / 'workspace.tar.gz').stat().st_size,
    retained_link_inputs=len(c['retained_link_inputs']), GPU_work_started=False)))
