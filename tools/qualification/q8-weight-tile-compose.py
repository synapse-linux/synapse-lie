# SPDX-License-Identifier: MIT
"""Reversible weight-load mapping over the one selected numerical body."""
import hashlib
import json
from pathlib import Path

EDITS = (
    ('    const auto* w=weights+blockIdx.x*blocks+kb;',
     '    const size_t weight_block=size_t(blockIdx.x)*blocks+kb;\n'
     '    const auto *packet=weights+lie_q8_weight_tile_code_byte(weight_block,unsigned(kqs));\n'
     '    const uint2 tile_weight_codes=*reinterpret_cast<const uint2*>(packet);'),
    ('      v[j][i]=get_int_b2(w->qs,kqs+i);',
     '      v[j][i]=__builtin_bit_cast(int,i==0?tile_weight_codes.x:tile_weight_codes.y);'),
    ('    dw[j]=w->d;',
     '    dw[j]=__ushort_as_half(*reinterpret_cast<const unsigned short*>(\n'
     '        weights+lie_q8_weight_tile_scale_byte(weight_block)));'),
)


def compose(raw):
    text = raw.decode('utf-8')
    for before, after in EDITS:
        if text.count(before) != 1 or after in text:
            raise ValueError('Selected Q8 load anchor changed: ' + before)
        text = text.replace(before, after, 1)
    reverse = text
    for before, after in reversed(EDITS):
        reverse = reverse.replace(after, before, 1)
    if reverse.encode() != raw:
        raise ValueError('Original Q8 body cannot be restored exactly')
    return text.encode(), dict(canonical_sha256=hashlib.sha256(raw).hexdigest(),
        reverse_projection_exact=True, persistent_numerical_copy=False,
        only_change='Weight delivery from lossless eight-block272-byte tiles; one pointer,aligned eight-byte code packets,original scale bits nearby.',
        input_loads_products_FMAs_reduction_barrier_geometry_unchanged=True,
        new_quantization=False, new_precision_narrowing=False)


if __name__ == '__main__':
    import sys
    source, destination = map(Path, sys.argv[1:])
    raw, record = compose(source.read_bytes())
    destination.write_bytes(raw)
    destination.with_suffix('.composition.json').write_text(json.dumps(record, indent=2) + '\n')
