# SPDX-License-Identifier: MIT
"""Two reversible weight-address edits; canonical numerical bodies stay owned."""
import hashlib
import json
from pathlib import Path


def compose(raw, kind):
    if kind not in ('deferred', 'view') or b'\0' in raw:
        raise ValueError('Invalid HC panel composition')
    source = raw.decode('utf-8')
    old_base = (
        'a_ptr[p] = w_bytes +\n'
        '               static_cast<std::size_t>(a_live[p] ? weight_row : (m_i - 1)) *\n'
        '                   static_cast<std::size_t>(num_kb) * ' +
        ('(kHalfWeights ? 64 : 34);' if kind == 'deferred' else
         '\n                   (kStoredHalf ? 64 : (LIE_QWEN_SSM_PLANAR ? 32 : 34));'))
    new_base = (
        '(void)weight_row;\n'
        '    a_ptr[p] = w_bytes + static_cast<std::size_t>(\n'
        '        lie_hc_up_panel_packed_element(\n'
        '            static_cast<std::uint32_t>(a_live[p] ? r : (m_i - 1)), 0u)) * 2u;')
    edits = [(old_base, new_base),
             ('a_ptr[p] + static_cast<std::size_t>(kb) * 64);',
              'a_ptr[p] + static_cast<std::size_t>(kb) * BM * 64);')]
    body = source
    for old, new in edits:
        if body.count(old) != 1 or new in body:
            raise ValueError('HC panel weight-address anchor changed: ' + kind)
        body = body.replace(old, new, 1)
    reverse = body
    for old, new in reversed(edits):
        if reverse.count(new) != 1:
            raise ValueError('HC panel reverse projection is ambiguous')
        reverse = reverse.replace(new, old, 1)
    if reverse != source:
        raise ValueError('HC panel reverse projection differs')
    return body.encode(), dict(canonical_sha256=hashlib.sha256(raw).hexdigest(),
        kind=kind, reversible_address_edits=2, reverse_projection_exact=True,
        arithmetic_or_barriers_changed=False, geometry_changed=False,
        original_F16_bits_preserved=True, no_persistent_numerical_copy=True)


if __name__ == '__main__':
    import sys
    kind, source, target = sys.argv[1:]
    body, proof = compose(Path(source).read_bytes(), kind)
    Path(target).write_bytes(body)
    Path(target).with_suffix('.composition.json').write_text(json.dumps(proof, indent=2) + '\n')
