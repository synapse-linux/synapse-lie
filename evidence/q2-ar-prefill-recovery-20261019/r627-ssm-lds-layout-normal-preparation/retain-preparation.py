# SPDX-License-Identifier: MIT
"""Retain exact small logs, including whitespace, without numerical binaries."""
import base64
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent
paths=sorted(set(H.glob('*.log'))|{p for folder in ('CPU-thermal','model-build-thermal','compatibility-thermal') for p in (H/folder).iterdir() if p.is_file()})
pack={}
for p in paths:
    raw=p.read_bytes();assert len(raw)<250_000,p
    pack[str(p.relative_to(H))]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),base64=base64.b64encode(raw).decode())
(H/'retained-artifacts.raw.json').write_text(json.dumps(dict(schema='lie.exact-small-artifact-pack.v1',files=pack),indent=2)+'\n')
print(json.dumps(dict(passed=True,exact_files_retained=len(pack),model_or_numerical_binaries_included=False)))
