# SPDX-License-Identifier: MIT
"""Native archive identity/relocation only; no model or GPU qualification."""
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
import tempfile

build = Path(sys.argv[1]).resolve()
environment = {k: v for k, v in os.environ.items() if not k.startswith('LIE_AGENT_')}
with tempfile.TemporaryDirectory(prefix='lie-agent-native-package-') as temporary:
    root = Path(temporary)
    result = subprocess.run(['cpack', '--config', str(build/'CPackConfig.cmake'), '-B', str(root)],
                            env=environment, capture_output=True, text=True, timeout=45)
    assert result.returncode == 0, result.stderr
    archive, = root.glob('*-NATIVE-lie-agent-base.tar.gz')
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == archive.with_suffix('.gz.sha256').read_text().split()[0]
    prefix = root/'relocated native'
    with tarfile.open(archive) as stream:
        for member in stream:
            path = PurePosixPath(member.name)
            assert not path.is_absolute() and '..' not in path.parts
            assert member.isfile() or member.isdir()
            target = prefix.joinpath(*path.parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(stream.extractfile(member).read())
                target.chmod(member.mode & 0o777)
    metadata = json.loads((prefix/'share/lie-agent/build.json').read_text())
    assert metadata['inference_backend'] == 'NATIVE' and metadata['features']['native_core']
    result = subprocess.run([str(prefix/'bin/lie-agent'), '--build-info'], env=environment,
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)['inference_backend'] == 'NATIVE'
    assert 'AddressSanitizer' not in result.stderr and 'runtime error:' not in result.stderr
    assert (prefix/'bin/lie-agent-child').is_file()
    inventory = json.loads((prefix/'share/doc/lie-agent/licenses/notice-index.json').read_text())
    for entry in inventory['entries']:
        path = PurePosixPath(entry['path'])
        assert not path.is_absolute() and '..' not in path.parts
        data = prefix.joinpath('share/doc/lie-agent', *path.parts).read_bytes()
        assert len(data) == entry['bytes'] and hashlib.sha256(data).hexdigest() == entry['sha256']
print('Native archive relocation/identity/notices passed; no model inference.')
