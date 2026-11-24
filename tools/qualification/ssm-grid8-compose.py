# SPDX-License-Identifier: MIT
"""One reversible group-width coordinate edit over the selected current body."""
import hashlib
import importlib.util
import json
from pathlib import Path
spec = importlib.util.spec_from_file_location('ssm_grid8_retained_composer', Path(__file__).with_name('ssm-k32-loop-compose.py'))
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
BEFORE = 'lie_ssm_grid4_fixed_unchecked(blockIdx.x,blockIdx.y)'
AFTER = 'lie_ssm_grid8_fixed_unchecked(blockIdx.x,blockIdx.y)'


def compose(raw):
    fixed, proof = base.grid.compose(raw)
    if fixed.count(BEFORE.encode()) != 1 or AFTER.encode() in fixed:
        raise ValueError('Selected current grid coordinate changed')
    changed = fixed.replace(BEFORE.encode(), AFTER.encode(), 1)
    assert changed.replace(AFTER.encode(), BEFORE.encode(), 1) == fixed
    return changed, dict(canonical_sha256=hashlib.sha256(raw).hexdigest(),
        parent_grid4_sha256=hashlib.sha256(fixed).hexdigest(), parent_proof=proof,
        only_new_change='Fixed block feature group width 4 to 8', reverse_projection_exact=True,
        numerical_values_or_K16_order_changed=False, original_operand_requests_unchanged=True,
        CTA_barriers_unchanged=True, grid=[16, 64, 1], rows=2048, private_qualifier_only=True)


def rename(raw, operation):
    return getattr(base, operation)(raw).replace(b'SsmK32Loop', b'SsmGrid8').replace(
        b'ssm_k32_loop', b'ssm_grid8').replace(b'ssm-k32-loop', b'ssm-grid8')


if __name__ == '__main__':
    import sys
    src, dst = map(Path, sys.argv[2:])
    if sys.argv[1] in ['--host-test', '--entry', '--native-declarations']:
        operation = {'--host-test': 'host_test', '--entry': 'entry', '--native-declarations': 'native_declarations'}[sys.argv[1]]
        dst.write_bytes(rename(src.read_bytes(), operation))
    elif sys.argv[1] == '--body':
        out, proof = compose(src.read_bytes())
        dst.write_bytes(out)
        dst.with_suffix('.composition.json').write_text(json.dumps(proof, indent=2) + '\n')
    else:
        raise SystemExit('Unknown SSM grid8 composition operation')
