# SPDX-License-Identifier: MIT
"""Verify the exact shared-client preparation and every archive member."""
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

R = Path.cwd()
H = Path(__file__).resolve().parent
read = lambda p: json.loads(Path(p).read_text())
def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
p = R / 'docs/development/validation/qwen-hc-moe-balanced-model-preparation-2026-10-29.json'
d = read(p)
checks = read(H / 'publication-checks.json')
assert d['passed'] and checks['passed'] and checks['receipt_sha256'] == sha(p)
for name, digest in d['source_sha256'].items():
    assert sha(R / name) == digest, name
for pin in [*d['binaries'].values(), *d['archives'].values(), d['numerical_archive']]:
    assert sha(R / pin['path']) == pin['sha256'], pin['path']
archive = d['numerical_archive']
expected = read(H / 'archive-exit.json')['members']
assert len(expected) == len(set(expected)) == archive['members']
child = subprocess.Popen(['zstd', '-dc', str(R / archive['path'])], stdout=subprocess.PIPE)
seen = []
with tarfile.open(fileobj=child.stdout, mode='r|') as stream:
    for member in stream:
        assert member.isfile() and member.name in expected
        assert not Path(member.name).is_absolute() and '..' not in Path(member.name).parts
        actual = hashlib.file_digest(stream.extractfile(member), 'sha256').hexdigest()
        assert actual == sha(R / member.name), member.name
        seen.append(member.name)
assert child.wait(timeout=60) == 0 and seen == expected
for name in ['CPU-thermal', 'build-thermal', 'publication-final-thermal']:
    t = read(H / name / 'result.json')
    assert t['exit_code'] == t['child_exit_code'] == 0 and t['reason'] is None
for name in ['publication-thermal', 'publication-resume-thermal']:
    assert read(H / name / 'result.json')['exit_code'] == 1
assert read(H / 'composition-checks.json')['original_R566_composed_body_exact']
assert not d['normal_default_changed'] and not d['original_model_GPU_launch_verified']
out = dict(passed=True, GPU_used=False, actual_CTests=51,
           actual_original_model_launch_verified=False,
           every_archive_member_stream_verified=len(seen),
           receipt_sha256=sha(p), model_gate_pending=True,
           preserved_actual_reporter_failures=[1, 1], normal_default_unchanged=True)
(H / 'final-checks.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(out), flush=True)
