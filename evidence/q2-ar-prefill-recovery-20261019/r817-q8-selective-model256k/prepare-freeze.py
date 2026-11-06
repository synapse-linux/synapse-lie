# SPDX-License-Identifier: MIT
"""Retain the model admission checker, pinning the actual R816 closure."""
from pathlib import Path
import ast

H = Path(__file__).resolve().parent
OLD = H.parent / 'r758-q8-cu-normal-model256k'
text = (OLD / 'freeze-plan.py').read_text()
changes = [
    ("P = H.parent / 'r757-q8-cu-normal-build-r6'", "P = H.parent / 'r816-q8-selective-model-build'"),
    ("method-r2-thermal/result.json", "method-thermal/result.json"),
    ("review['actual_CTests'] == 26", "review['actual_CTests'] == 10"),
    ("== 7364", "== 7644"),
]
for old, new in changes:
    assert old in text, old
    text = text.replace(old, new)
(H / 'freeze-plan.py').write_text(text)
text = (OLD / 'test-freeze.py').read_text().replace('all7364_closed_hashes_verified', 'all7644_closed_hashes_verified')
(H / 'test-freeze.py').write_text(text)
for name in ('freeze-plan.py', 'test-freeze.py'):
    ast.parse((H / name).read_bytes())
print('Prepared R816-bound model freeze and admission rejection tests; no remote activity.')
