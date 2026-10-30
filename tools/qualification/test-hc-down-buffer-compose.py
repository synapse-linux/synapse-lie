# SPDX-License-Identifier: MIT
"""Refuse altered/ambiguous canonical input; preserve the arithmetic verbatim."""
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('hc_buffer_compose', HERE/'hc-down-buffer-compose.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
raw = (HERE.parents[1]/'kernels/hip/qwen_flash/hc_down_f16_body.inc').read_bytes()
body, proof = module.compose(raw)
assert proof['reverse_projection_exact'] and proof['reversible_edits'] == 9
assert body != raw and not proof['numerical_values_or_order_changed']
assert not proof['geometry_or_barriers_changed']
negatives = 0
for old, _ in module.EDITS:
    for altered in (raw.replace(old.encode(), b'/* missing address anchor */'),
                    raw+b'\n'+old.encode()+b'\n'):
        try:
            module.compose(altered)
        except AssertionError:
            negatives += 1
        else:
            raise AssertionError('Altered or ambiguous canonical source was accepted')
for altered in (body, raw+b'\0'):
    try:
        module.compose(altered)
    except AssertionError:
        negatives += 1
    else:
        raise AssertionError('Already composed or invalid source was accepted')
assert negatives == 20
print(json.dumps(dict(GPU_used=False, reverse_projection_exact=True,
    reversible_address_edits=9, composition_negatives=negatives,
    arithmetic_and_barriers_unchanged=True)))
