# SPDX-License-Identifier: MIT
"""Retain the exact measured R558 clients once, independent of build cleanup."""
import hashlib
import json
import os
import subprocess
import tarfile
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
SOURCE = H.parent/'r558-q2-panel-short-policy'
read = lambda path: json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


assert all(os.environ.get(k) == '-1' for k in ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'])
assert read(H/'publication-verification.json')['passed']
build = read(SOURCE/'bound-build-receipt.json')
pins = build['binaries']
assert set(pins) == {'bench', 'server', 'captured'}
for pin in pins.values():
    assert sha(R/pin['path']) == pin['sha256']
parents = {(R/pin['path']).parent for pin in pins.values()}
assert len(parents) == 1
directory = next(iter(parents))
archive_path = SOURCE/'qualified-clients.tar.zst'
names = {(R/pin['path']).name: (role, pin) for role, pin in pins.items()}
argv = ['tar', '-I', '/usr/bin/zstd -q -T1 -3 --long=27', '-cf', '-', '-C', str(directory), *sorted(names)]
with archive_path.open('xb') as output:
    packed = subprocess.run(argv, stdout=output, stderr=subprocess.PIPE)
assert packed.returncode == 0, packed.stderr.decode(errors='replace')
decoder = subprocess.Popen(['/usr/bin/zstd', '-q', '-d', '-c', str(archive_path)],
    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
verified = []
try:
    with tarfile.open(fileobj=decoder.stdout, mode='r|') as archive:
        for member in archive:
            assert member.isfile() and member.name in names
            assert member.name not in [x['archive_member'] for x in verified]
            role, pin = names[member.name]
            stream = archive.extractfile(member)
            assert stream is not None
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            assert digest == pin['sha256'] and member.size == (R/pin['path']).stat().st_size
            verified.append(dict(role=role, archive_member=member.name, bytes=member.size, sha256=digest))
    while decoder.stdout.read(1024*1024):
        pass
    decoder.stdout.close()
    stderr = decoder.stderr.read()
    assert decoder.wait() == 0, stderr
finally:
    if decoder.poll() is None:
        decoder.terminate()
        decoder.wait(timeout=10)
assert {x['role'] for x in verified} == set(pins)
record = dict(passed=True, GPU_used=False, inference_run=False,
    archive_path=str(archive_path.relative_to(R)), archive_sha256=sha(archive_path),
    archive_bytes=archive_path.stat().st_size, codec='zstd3-long27-single-thread',
    source_build_receipt_sha256=sha(SOURCE/'bound-build-receipt.json'), clients=verified,
    measured_client='captured', no_binary_or_source_change=True, model_payload_access=False,
    source_script_sha256=sha(Path(__file__)), future_grant=False)
(SOURCE/'qualified-clients-archive.json').write_text(json.dumps(record, indent=2)+'\n')
print(json.dumps(record))
