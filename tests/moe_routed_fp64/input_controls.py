# SPDX-License-Identifier: MIT
"""Synthetic private-file contracts only; fake HIP never runs a real model."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile

os.umask(0o077)
binary = str(Path(sys.argv[1]).resolve())
environment = dict(os.environ, HIP_VISIBLE_DEVICES='-1', ROCR_VISIBLE_DEVICES='-1',
                   CUDA_VISIBLE_DEVICES='-1')
cases = 0


def check(path, expected):
    global cases
    result = subprocess.run([binary, '--input-only', str(path)], env=environment,
                            capture_output=True, timeout=15)
    if result.returncode != expected:
        raise AssertionError((result.returncode, expected, result.stderr.decode()))
    cases += 1


with tempfile.TemporaryDirectory(prefix='lie-MoE-input-') as directory:
    root = Path(directory)
    sizes={'routed-gate-selected.iq2': 16896000, 'routed-up-selected.iq2': 16896000, 'routed-input-last4.f16': 20480, 'routed-pair-last4.f32': 102400, 'routed-scaled-last4.f16': 51200, 'routed-inverse-last4.f32': 160, 'routed-down-selected.q2': 25804800, 'routed-output-last4.f16': 204800, 'moe-combine-weights-last4.f32': 160, 'moe-combine-shared-last4.f32': 40960, 'moe-combine-gate-last4.f32': 16, 'moe-router-last4.f32': 8208}
    for name, size in sizes.items():
        with (root/name).open('wb') as stream:
            stream.truncate(size)
    (root/'routed-inverse-last4.f32').write_bytes(b'\x00\x00\x80\x3f'*40)
    check(root, 0)
    os.chmod(root, 0o755)
    check(root, 1)
    os.chmod(root, 0o700)
    weight = root/'routed-pair-last4.f32'
    os.chmod(weight, 0o644)
    check(root, 1)
    os.chmod(weight, 0o600)
    for name, bad in [('routed-pair-last4.f32', b'\x00\x00\xc0\x7f'),
                      ('routed-gate-selected.iq2', b'\x00\x7e'),
                      ('moe-combine-shared-last4.f32', b'\x00\x00\xc0\x7f')]:
        with (root/name).open('r+b') as stream:
            stream.write(bad)
        check(root, 1)
        with (root/name).open('r+b') as stream:
            stream.write(bytes(len(bad)))
    weight.rename(root/'saved')
    weight.symlink_to('saved')
    check(root, 1)
    weight.unlink()
    (root/'saved').rename(weight)
    os.link(weight, root/'alias')
    check(root, 1)
    (root/'alias').unlink()
    with weight.open('r+b') as stream:
        stream.truncate(sizes[weight.name]-1)
    check(root, 1)
    check(root/'missing', 1)
assert cases == 10
print('HOST MoE FFN file contracts:10 cases PASS; NOT INFERENCE')
