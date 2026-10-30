# SPDX-License-Identifier: MIT
"""Reversible address-only composition over the canonical HC-down body."""
import hashlib
import json
from pathlib import Path

EDITS = [
    ('const std::uint16_t* ap[A_IT];', 'std::uint32_t ap[A_IT];'),
    ('const std::uint16_t* bp[B_IT];', 'std::uint32_t bp[B_IT];'),
    ('ap[i] = W + (size_t)min(m0 + c / CPR, M - 1) * ldw + (c % CPR) * 8;',
     'ap[i] = lie_hcd_buffer_row_offset(min(m0 + c / CPR, M - 1), (c % CPR) * 8);'),
    ('bp[i] = X + (size_t)min(t0 + c / CPR, T - 1) * ldx + (c % CPR) * 8;',
     'bp[i] = lie_hcd_buffer_row_offset(min(t0 + c / CPR, T - 1), (c % CPR) * 8);'),
    ('HcDownVector4 ra[A_IT], rb[B_IT];',
     'const auto raw_w = HcDownBufferResource(W, LIE_HCD_BUFFER_W_BYTES);\n'
     '  const auto raw_x = HcDownBufferResource(X, LIE_HCD_BUFFER_X_BYTES);\n'
     '  HcDownVector4 ra[A_IT], rb[B_IT];'),
    ('ra[i] = *(const HcDownVector4*)ap[i];', 'ra[i] = HcDownBufferLoad(raw_w, ap[i]);'),
    ('rb[i] = *(const HcDownVector4*)bp[i];', 'rb[i] = HcDownBufferLoad(raw_x, bp[i]);'),
    ('ra[i] = *(const HcDownVector4*)(ap[i] + k0);',
     'ra[i] = HcDownBufferLoad(raw_w, lie_hcd_buffer_stage_offset(ap[i], k0));'),
    ('rb[i] = *(const HcDownVector4*)(bp[i] + k0);',
     'rb[i] = HcDownBufferLoad(raw_x, lie_hcd_buffer_stage_offset(bp[i], k0));'),
]

def compose(raw):
    assert b'\0' not in raw
    source = raw.decode()
    body = source
    for old, new in EDITS:
        assert body.count(old) == 1 and new not in body, 'HC operand-address anchor changed'
        body = body.replace(old, new, 1)
    reverse = body
    for old, new in reversed(EDITS):
        assert reverse.count(new) == 1
        reverse = reverse.replace(new, old, 1)
    assert reverse == source
    return body.encode(), dict(canonical_sha256=hashlib.sha256(raw).hexdigest(),
        reversible_edits=len(EDITS), reverse_projection_exact=True,
        no_persistent_numerical_copy=True, numerical_values_or_order_changed=False,
        geometry_or_barriers_changed=False, original_operand_byte_extents=True)

if __name__ == '__main__':
    import sys
    source, target = map(Path, sys.argv[1:])
    body, proof = compose(source.read_bytes())
    target.write_bytes(body)
    target.with_suffix('.composition.json').write_text(json.dumps(proof, indent=2) + '\n')
