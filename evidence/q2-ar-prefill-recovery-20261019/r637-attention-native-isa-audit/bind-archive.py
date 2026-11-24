# SPDX-License-Identifier: MIT
"""Verify the audited image is embedded in the real archive and client bytes."""
import hashlib
import json
import mmap
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
E = H.parent
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


audit = read(H / 'audit.json')
assert audit['passed']
image = (R / audit['module']).read_bytes()
assert hashlib.sha256(image).hexdigest() == audit['module_sha256']
build = read(E / 'r627-ssm-lds-layout-normal-preparation/build-receipt.json')
archive = R / build['archives']['model']['path']
assert sha(archive) == build['archives']['model']['sha256']
members = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-ar', 't', str(archive)], text=True).splitlines()
assert members.count('attention.hip.o') == 1
member = subprocess.check_output(['/opt/rocm/llvm/bin/llvm-ar', 'p', str(archive), 'attention.hip.o'])
assert member.count(image) == 1
plan = read(E / 'r636-q2-code-global32-model256k/window-plan.json')
clients = {name: dict(row) for name, row in build['binaries'].items()}
clients['actual_R636_client'] = dict(path=plan['local_inputs']['qwen-bench'],
                                    sha256=plan['control_binary_sha256'])
for name, row in clients.items():
    path = R / row['path']
    assert sha(path) == row['sha256'], name
    with path.open('rb') as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as data:
        offset = data.find(image)
        assert offset >= 0, name
        assert data.find(image, offset + 1) == -1, name
    row['complete_image_offset'] = offset
result = dict(passed=True, GPU_used=False, new_model_inference=False,
              native_archive=build['archives']['model'], member='attention.hip.o',
              member_sha256=hashlib.sha256(member).hexdigest(),
              module_sha256=audit['module_sha256'], complete_image_embedded_once_in_member=True,
              clients=clients, all_client_image_bytes_exact=True,
              actual_R636_host_client_bound=True, runtime_module_capture_claimed=False,
              binding_source_sha256=sha(Path(__file__)))
(H / 'archive-binding.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(dict(passed=True, clients_bound=len(clients), GPU_used=False,
                      complete_image_embedded_in_actual_R636_client=True,
                      runtime_module_capture_claimed=False)))
