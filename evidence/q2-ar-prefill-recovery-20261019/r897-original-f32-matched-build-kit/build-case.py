# SPDX-License-Identifier: MIT
"""Unpack the exact frozen owned workspace and run one GPU-masked build."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile


def safe_name(name):
    if not isinstance(name, str) or any(ord(c) < 32 or ord(c) == 127 for c in name):
        return False
    path = PurePosixPath(name)
    return (bool(name) and str(path) == name and not path.is_absolute() and
            '..' not in path.parts and not any(part in ('.git', '.aws', '.codex', '.agents') for part in path.parts))


def unpack(archive_path, manifest, workspace):
    assert isinstance(manifest, dict) and 0 < len(manifest) <= 20000
    assert all(safe_name(name) for name in manifest)
    for row in manifest.values():
        assert isinstance(row, dict) and set(row) == {'bytes', 'sha256'}
        assert type(row['bytes']) is int and 0 <= row['bytes'] <= 128 * 1024**2
        assert isinstance(row['sha256'], str) and len(row['sha256']) == 64
        assert all(c in '0123456789abcdef' for c in row['sha256'])
    assert sum(row['bytes'] for row in manifest.values()) <= 2 * 1024**3
    workspace.mkdir(mode=0o700, exist_ok=False)
    seen = set()
    with tarfile.open(archive_path, 'r:gz') as archive:
        for member in archive:
            name = member.name
            assert safe_name(name) and name in manifest and name not in seen and member.isfile()
            expected = manifest[name]
            assert 0 <= member.size == expected['bytes'] <= 128 * 1024**2
            target = workspace / name
            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            assert source is not None
            digest = hashlib.sha256()
            with source, target.open('xb') as output:
                remaining = member.size
                while remaining:
                    raw = source.read(min(remaining, 1024**2))
                    assert raw
                    output.write(raw)
                    digest.update(raw)
                    remaining -= len(raw)
            assert digest.hexdigest() == expected['sha256'], name
            target.chmod(0o644)
            seen.add(name)
    assert seen == set(manifest), 'Workspace inventory incomplete'


def main(root):
    root = Path(root)
    plan = json.loads((root / 'plan.json').read_bytes())
    assert all(os.environ.get(key) == '-1' for key in ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'))
    inputs = json.loads((root / 'workspace-inputs.json').read_bytes())
    unpack(root / 'workspace.tar.gz', inputs, root / 'workspace')
    script = root / 'workspace/tools/qualification/qwen_f32_stack_build.py'
    argv = [sys.executable, '-B', str(script), str(root / 'workspace')]
    timed_out = False
    with (root / 'build.stdout.log').open('xb') as output, (root / 'build.stderr.log').open('xb') as errors:
        child = subprocess.Popen(argv, cwd=root / 'workspace', stdout=output, stderr=errors)
        try:
            child.wait(timeout=plan['build_seconds'] - 20)
        except subprocess.TimeoutExpired:
            timed_out = True
            child.terminate()
            child.wait(timeout=10)
    record = dict(actual_exit_code=child.returncode, timed_out=timed_out, argv=argv,
                  GPU_masked=True, model_inference=False, future_grant=False)
    (root / 'build-case-result.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record), flush=True)
    return 124 if timed_out else child.returncode if child.returncode >= 0 else 1


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1]))
