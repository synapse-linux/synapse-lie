# SPDX-License-Identifier: MIT
"""Recover exact frozen source envelopes after checkout; never edit a checker."""
import base64
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent;R=H.parents[2]
p=json.loads((H/'window-plan.json').read_text())
for name,envelope in [('profile-review.py','profile-review-source.raw.json'),
                      ('replay.py','replay-source.raw.json')]:
    item=json.loads((H/envelope).read_text())
    raw=base64.b64decode(item['base64'],validate=True)
    expected=p['analysis_source_sha256'][str((H/name).relative_to(R))]
    assert item['path']==name and len(raw)==item['bytes']
    assert hashlib.sha256(raw).hexdigest()==item['sha256']==expected
    if name in p['staged_sha256']:assert expected==p['staged_sha256'][name]
    target=H/name
    assert not target.is_symlink()
    if target.exists():
        assert target.read_bytes()==raw
    else:
        with target.open('xb')as out:out.write(raw)
    print(name,expected)
