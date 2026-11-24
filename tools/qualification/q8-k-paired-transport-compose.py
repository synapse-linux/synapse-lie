# SPDX-License-Identifier: MIT
"""Reversible LDS field-layout change over the selected Q8 K-cooperative body."""
import hashlib
import json
from pathlib import Path

EDITS = (
    ('  __shared__ float products[steps][32];',
     '  __shared__ float2 terms[steps][32];'),
    ('  __shared__ float scales[steps][32];',
     '  // Each original F32 scale shares one aligned slot with its product.'),
    ('    products[step][lane]=Q8Materialize(__half2float(dw[j])*static_cast<float>(dot));',
     '    const float paired_product=Q8Materialize(__half2float(dw[j])*static_cast<float>(dot));'),
    ('    scales[step][lane]=__half2float(dx[j]);',
     '    terms[step][lane]=make_float2(paired_product,__half2float(dx[j]));'),
    ('      sum=Q8Materialize(__builtin_fmaf(products[step][lane],scales[step][lane],sum));',
     '      const float2 term=terms[step][lane];\n'
     '      sum=Q8Materialize(__builtin_fmaf(term.x,term.y,sum));'),
)


def compose(raw):
    text = raw.decode('utf-8')
    for before, after in EDITS:
        if text.count(before) != 1 or after in text:
            raise ValueError('Native Q8 transport anchor changed: ' + before)
        text = text.replace(before, after, 1)
    reverse = text
    for before, after in reversed(EDITS):
        reverse = reverse.replace(after, before, 1)
    if reverse.encode('utf-8') != raw:
        raise ValueError('Native Q8 body cannot be restored exactly')
    return text.encode('utf-8'), dict(
        canonical_sha256=hashlib.sha256(raw).hexdigest(),
        only_change='F32 product/scale LDS fields interleaved in aligned float2 slots',
        reverse_projection_exact=True,
        new_precision_narrowing=False,
        products_FMAs_reduction_and_barrier_order_changed=False,
        original_Q8_bytes_and_global_loads_unchanged=True,
        intended_LDS_bytes=2560,
        compiled_wide_LDS_instructions_unverified=True,
        persistent_numerical_copy=False,
    )


if __name__ == '__main__':
    import sys
    source, destination = map(Path, sys.argv[1:])
    body, proof = compose(source.read_bytes())
    destination.write_bytes(body)
    destination.with_suffix('.composition.json').write_text(json.dumps(proof, indent=2) + '\n')
