# SPDX-License-Identifier: MIT
"""Reuse the qualified OFF read-only observer with only the ON plan identity."""
import hashlib
import json
from pathlib import Path

HOME = Path(__file__).resolve().parent
REFERENCE = HOME.parent / 'halo-q2-mini-nothink-mtp-20261108-r893/inspect-active-task-periods.py'
REFERENCE_SHA = '1cf48afdef84536a4846a466b1d0bbd24fe451f896f18bef9df5b07ea05508d3'
OLD = '201b69841d7fedea965e4eafb425e21a3c0f718387fd6a262e323e71f3953741'
NEW = '4436fba3ecb3adbca40b122160117146f67443da83c6fa5de2550d0164c43f8b'
raw = REFERENCE.read_bytes()
assert hashlib.sha256(raw).hexdigest() == REFERENCE_SHA
source = raw.decode()
assert source.count(OLD) == 1
source = source.replace(OLD, NEW)
assert source.replace(NEW, OLD).encode() == raw
assert hashlib.sha256((HOME / 'window-plan.json').read_bytes()).hexdigest() == NEW
binding = dict(reference_source_sha256=REFERENCE_SHA, plan_sha256=NEW,
               transformed_source_sha256=hashlib.sha256(source.encode()).hexdigest(),
               configuration_only_change=True, read_only=True, new_model_request=False,
               original_harness_modified=False, future_grant=False)
record = HOME / 'active-observer-source-binding.json'
if record.exists():
    assert json.loads(record.read_bytes()) == binding
else:
    with record.open('x') as target:
        json.dump(binding, target, indent=2)
        target.write('\n')
exec(compile(source, str(REFERENCE), 'exec'), dict(__file__=__file__, __name__='__main__'))
