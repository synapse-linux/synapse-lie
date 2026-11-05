# SPDX-License-Identifier: MIT
"""Package one candidate TU and exact selected native object; no GPU/build."""
import ast
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile

home = Path(__file__).resolve().parent
root = home.parents[2]
prior = home.parent / 'r728-attention-chunk2048-preparation'
label = 'lie-q8-subwave-pairs-build-20261105-r737'
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
host = json.loads((home.parent / 'r736-q8-subwave-pairs-preparation/host-verification.json').read_text())
assert host['passed'] and not host['GPU_used'] and not host['HIP_compiled']
for path, expected in host['artifact_sha256'].items():
    assert sha(root / path) == expected, path
source = (prior / 'build-controller.py').read_text()
source = source.replace('lie-attention-chunk2048-build-20261105-r728', label)
source = source.replace('synapse-lie.attention-chunk2048-masked-build.v1', 'synapse-lie.q8-subwave-pairs-masked-build.v1')
(home / 'build-controller.py').write_text(source)
for name in ('owned-build-helpers.py', 'helper-preservation.json', 'build-controller-base.py',
             'test-build-method.py', 'launch-build.py', 'drive-build.py', 'collect-build.py'):
    shutil.copyfile(prior / name, home / name)
for name, changes in {
    'build-case.py': [('build-chunk.py', 'build-q8.py')],
    'external-build-check.py': [('lie-attention-chunk2048-build-20261105-r728', label)],
}.items():
    text = (prior / name).read_text()
    for before, after in changes:
        assert before in text
        text = text.replace(before, after)
    (home / name).write_text(text)
# Keep all lifecycle function bodies exactly as the already qualified keeper.
tree = ast.parse(source)
embedded = [n.value.value for n in tree.body if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == 'HELPER_SOURCE' for t in n.targets)]
assert embedded == [(home / 'owned-build-helpers.py').read_text()]
assert sha(home / 'owned-build-helpers.py') == json.loads((home / 'helper-preservation.json').read_text())['helper_sha256']
archive = root / 'build/attention-tagged-normal-r718/libgufo_qwen38_flash_next.a'
members = subprocess.check_output(['ar', 't', str(archive)], text=True).splitlines()
assert members.count('vector.hip.o') == 1
control = home / 'control-vector.o'
with control.open('xb') as output:
    subprocess.run(['ar', 'p', str(archive), 'vector.hip.o'], stdout=output, check=True)
sys.path.insert(0, str(root / 'tools/qualification'))
from hip_codeobjects import extract_codeobjects
images = extract_codeobjects(control, home / 'selected-native-images')
assert len(images) == 1
expected = json.loads((home.parent / 'r667-q8-paired-transport-preparation/static-audit.json').read_text())['current_normal_vector_image']
assert sha(images[0]) == expected['sha256']
assert images[0].read_bytes() == (root / expected['path']).read_bytes()
names = {'LICENSE', 'third_party/gufo-NOTICE', 'src/models/qwen_vector.c',
    'tools/qualification/q8_subwave_pairs/CMakeLists.txt',
    'tools/qualification/q8-subwave-pairs-probe.hip',
    'tools/qualification/q8-subwave-pairs-map.h',
    'tools/qualification/q8-subwave-pairs-binding.h',
    'tools/qualification/q8-subwave-pairs-entry.inc',
    'tools/qualification/q8-subwave-pairs-compose.py',
    'tools/qualification/test-q8-subwave-pairs-compose.py',
    'tools/qualification/test-q8-subwave-pairs-map.c',
    'tools/qualification/test-q8-subwave-pairs.cpp',
    'tools/qualification/hip_codeobjects.py', 'tools/qualification/amdgpu_function_isa.py',
    'kernels/hip/qwen_flash/q8_ahead_body.inc', 'kernels/hip/qwen_flash/vector.hip'}
names.update(str(p.relative_to(root)) for p in (root / 'include').rglob('*.h'))
queue = [root / 'tools/qualification/q8-subwave-pairs-probe.hip']
seen = set()
generated = {'q8-subwave-pairs-body.inc', 'q8-subwave-pairs-materialize.inc'}
while queue:
    path = queue.pop().resolve()
    if path in seen:
        continue
    seen.add(path)
    names.add(str(path.relative_to(root)))
    for relative in re.findall(r'^\s*#\s*include\s+"([^"]+)"', path.read_text(), re.MULTILINE):
        if relative in generated:
            continue
        choices = [(path.parent / relative).resolve(), (root / 'include' / relative).resolve()]
        existing = [p for p in choices if p.is_file()]
        assert existing, (str(path), relative)
        queue.append(existing[0])
package = home / 'package-inputs'
package.mkdir(exist_ok=False)
mapping = {name: root / name for name in names}
mapping.update({'control-vector.o': control, 'build-q8.py': home / 'build-q8.py', 'audit-object.py': home / 'audit-object.py'})
for name, path in mapping.items():
    assert path.is_file() and not path.is_symlink()
    destination = package / name
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, destination)
contract = dict(selected_parent_image_sha256=sha(images[0]),
    selected_parent_object_sha256=sha(control), selected_archive_sha256=sha(archive),
    selected_archive_member='vector.hip.o', selected_normal='R718',
    native_module_kernels=96, native_control_recompiled=False,
    host_qualification_sha256=sha(home.parent / 'r736-q8-subwave-pairs-preparation/host-verification.json'),
    source_sha256={str(path.relative_to(root)): sha(path) for path in mapping.values()})
(package / 'contract.json').write_text(json.dumps(contract, indent=2) + '\n')
inventory = {str(p.relative_to(package)): dict(bytes=p.stat().st_size, sha256=sha(p))
             for p in package.rglob('*') if p.is_file()}
(home / 'workspace-inputs.json').write_text(json.dumps(inventory, indent=2) + '\n')
with tarfile.open(home / 'workspace.tar.gz', 'w:gz') as output:
    for name, pin in sorted(inventory.items()):
        info = tarfile.TarInfo(name)
        info.size, info.mode = pin['bytes'], 0o644
        output.addfile(info, io.BytesIO((package / name).read_bytes()))
(home / 'workspace-export.json').write_text(json.dumps(dict(passed=True, GPU_used=False,
    single_private_HIP_compile_planned=True, native_control_recompile_planned=False,
    archive_sha256=sha(home / 'workspace.tar.gz'), manifest_sha256=sha(home / 'workspace-inputs.json'),
    source_sha256=contract['source_sha256'], input_files=len(inventory)), indent=2) + '\n')
print(json.dumps(dict(passed=True, input_files=len(inventory), archive_bytes=(home / 'workspace.tar.gz').stat().st_size,
                      selected_native_image_sha256=sha(images[0]), GPU_used=False)))
