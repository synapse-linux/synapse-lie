#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Restore the existing qualified LIE benchmark source, not another benchmark."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Existing owned LIE source snapshot')
    args = parser.parse_args()
    source = args.source.resolve()
    if not source.is_relative_to(ROOT.parents[1]):
        raise ValueError('Only first-party source inside the owned LIE repository is accepted')
    manifest = json.loads((ROOT/'config/glm53-lie-bench-source.json').read_text())
    out = ROOT/manifest['source']
    if out.exists():
        raise ValueError('Refusing to overwrite the retained source snapshot')
    verified = {}
    for name, digest in manifest['files'].items():
        relative = Path(name)
        path = source/relative
        if relative.is_absolute() or '..' in relative.parts or path.is_symlink():
            raise ValueError('Invalid source member')
        if not path.resolve().is_relative_to(source) or not path.is_file():
            raise ValueError('Source member is not a regular owned file')
        if path.stat().st_size > 16000000:
            raise ValueError('Source member exceeds the source-only bound')
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError('Qualified source differs: '+name)
        verified[name] = data
    out.mkdir()
    for name, data in verified.items():
        path = out/name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    print(json.dumps(dict(source=str(out), verified_files=len(verified),
                          benchmark_source_changed=False, model_run=False)))


if __name__ == '__main__':
    main()
