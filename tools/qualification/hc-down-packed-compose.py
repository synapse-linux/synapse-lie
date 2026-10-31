# SPDX-License-Identifier: MIT
"""Reversible LDS-only adaptation of the sole original HC arithmetic body."""
import hashlib
import json
from pathlib import Path

EDITS = [
    ('constexpr int LDS = BK + 8, CPR = BK / 8;',
     'constexpr int LDS = BK, CPR = BK / 8;'),
    ('al[i] = c < BM * CPR ? (c / CPR) * LDS + (c % CPR) * 8 : -1;',
     'al[i] = c < BM * CPR ? lie_hcd_packed_offset(c / CPR, (c % CPR) * 8, LDS) : -1;'),
    ('bl[i] = c < BN * CPR ? (c / CPR) * LDS + (c % CPR) * 8 : -1;',
     'bl[i] = c < BN * CPR ? lie_hcd_packed_offset(c / CPR, (c % CPR) * 8, LDS) : -1;'),
    ('HcDownFragment16(As[s] + (wm * WTM + i * 16 + r) * LDS + kk)',
     'HcDownPackedFragment16(As[s], wm * WTM + i * 16 + r, kk, LDS)'),
    ('HcDownFragment16(Bs[s] + (wn * WTN + j * 16 + r) * LDS + kk)',
     'HcDownPackedFragment16(Bs[s], wn * WTN + j * 16 + r, kk, LDS)'),
]


def compose(raw):
    assert b'\0' not in raw
    original = raw.decode()
    body = original
    for old, new in EDITS:
        assert body.count(old) == 1 and new not in body, 'HC LDS anchor changed'
        body = body.replace(old, new, 1)
    reverse = body
    for old, new in reversed(EDITS):
        assert reverse.count(new) == 1
        reverse = reverse.replace(new, old, 1)
    assert reverse == original
    return body.encode(), dict(
        canonical_sha256=hashlib.sha256(raw).hexdigest(),
        reversible_edits=len(EDITS), reverse_projection_exact=True,
        persistent_numerical_copy=False, arithmetic_or_K_order_changed=False,
        barriers_or_global_loads_changed=False, packed_LDS_only=True)


if __name__ == '__main__':
    import sys
    source, target = map(Path, sys.argv[1:])
    body, record = compose(source.read_bytes())
    target.write_bytes(body)
    target.with_suffix('.composition.json').write_text(json.dumps(record, indent=2) + '\n')
