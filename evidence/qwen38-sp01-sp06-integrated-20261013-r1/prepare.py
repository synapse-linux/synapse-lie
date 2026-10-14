#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Freeze the current tracked worktree, including edits, for one Spark window."""
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

repo = Path(__file__).resolve().parents[2]
out = Path(__file__).resolve().parent
paths = subprocess.check_output(['git', 'ls-files', '-z'], cwd=repo).split(b'\0')
files = []
with tarfile.open(out / 'source.tar.gz', 'w:gz', compresslevel=1) as tar:
    for raw in paths:
        if not raw:
            continue
        rel = raw.decode()
        path = repo / rel
        if not path.is_file() or path.is_symlink():
            continue
        content = path.read_bytes()
        files.append({'path': rel, 'size': len(content),
                      'sha256': hashlib.sha256(content).hexdigest()})
        tar.add(path, arcname=rel, recursive=False)
(out / 'source-manifest.json').write_text(json.dumps(
    {'schema': 'synapse-lie.source-manifest.v1', 'files': files},
    separators=(',', ':')) + '\n')
print(json.dumps({'files':len(files),
                  'archive_sha256':hashlib.sha256((out/'source.tar.gz').read_bytes()).hexdigest(),
                  'manifest_sha256':hashlib.sha256((out/'source-manifest.json').read_bytes()).hexdigest()}))
