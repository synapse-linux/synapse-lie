# SPDX-License-Identifier: MIT
"""Reuse the completed native-trial reader with the ON plan and first task."""
import hashlib
import json
from pathlib import Path

HOME=Path(__file__).resolve().parent
REFERENCE=HOME.parent/'halo-q2-mini-nothink-mtp-20261108-r893/inspect-completed-task-1-phase-timing-qualified.py'
EXPECTED='7860e2b10123d509f5f20b44a3d18bbc391867ba36bb6e55d4028e9e3a970578'
raw=REFERENCE.read_bytes();assert hashlib.sha256(raw).hexdigest()==EXPECTED
source=raw.decode()
changes={
 '201b69841d7fedea965e4eafb425e21a3c0f718387fd6a262e323e71f3953741':
 '4436fba3ecb3adbca40b122160117146f67443da83c6fa5de2550d0164c43f8b',
 "task=='fix-ocaml-gc'":"task=='break-filter-js-from-html'"}
for before,after in changes.items():
    assert source.count(before)==1
    source=source.replace(before,after)
restored=source
for before,after in changes.items():restored=restored.replace(after,before)
assert restored.encode()==raw
with(HOME/'completed-first-source-binding.json').open('x')as target:
    json.dump(dict(reference_source_sha256=EXPECTED,
        transformed_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
        configuration_only_changes=changes,read_only=True,new_model_request=False,
        original_harness_modified=False,future_grant=False),target,indent=2)
    target.write('\n')
exec(compile(source,str(REFERENCE),'exec'),dict(__file__=__file__,__name__='__main__'))
