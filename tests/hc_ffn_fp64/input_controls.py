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


with tempfile.TemporaryDirectory(prefix='lie-HC-input-') as directory:
    root = Path(directory)
    sizes={'ffn-down-weights.f16':6553600,'ffn-down-input-last16.f16':327680,
    'ffn-down-last16.f32':20480,'ffn-up-weights.f16':6553600,'ffn-low-last16.f16':10240,
    'ffn-normal-last16.f32':655360,'ffn-inject-weights.f32':163840,'ffn-mixed-last16.f32':163840,
    'ffn-mixed-last16.q8tile':46080}
    for name, size in sizes.items():
        with (root/name).open('wb') as stream:
            stream.truncate(size)
    check(root, 0)
    os.chmod(root, 0o755)
    check(root, 1)
    os.chmod(root, 0o700)
    weight = root/'ffn-down-last16.f32'
    os.chmod(weight, 0o644)
    check(root, 1)
    os.chmod(weight, 0o600)
    for name, bad in [('ffn-down-last16.f32', b'\x00\x00\xc0\x7f'),
                      ('ffn-down-weights.f16', b'\x00\x7e'),
                      ('ffn-normal-last16.f32', b'\x00\x00\xc0\x7f')]:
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
print('HOST HC FFN file contracts:10 cases PASS; NOT INFERENCE')
