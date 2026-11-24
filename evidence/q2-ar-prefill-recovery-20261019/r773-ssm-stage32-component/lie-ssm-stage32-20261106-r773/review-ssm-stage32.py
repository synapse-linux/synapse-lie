# SPDX-License-Identifier: MIT
"""Exact2048 selection identity over the retained complete SSM array oracle."""
import hashlib
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    'ssm_grid4_original_owner', Path(__file__).with_name('review-ssm-register-b.py'))
original = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)
SCHEMA = 'synapse-lie.ssm-stage32-component.v1'


def check(root, want):
    root = Path(root)
    raw = (root / 'plan.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == want
    p = json.loads(raw)
    assert p['schema'] == SCHEMA
    assert type(p['comparison_id']) is int and p['comparison_id'] == 1
    symbols = p['function_symbols']
    assert set(symbols) == {'parent', 'candidate', 'boundary', 'candidate_boundary'}
    assert 'DenseF16SsmGrid4FixedKernelILi256ELi128ELi2ELi8ELi1ELi1ELb0ELb1E' in symbols['parent']
    assert 'DenseF16SsmStage32KernelILi256ELi128ELi1ELi8ELi1ELi1ELb0ELb1E' in symbols['candidate']
    assert 'SsmConvBoundaryKernel' in symbols['boundary']
    assert 'SsmStage32BoundaryKernel' in symbols['candidate_boundary']
    assert len(set(symbols.values())) == 4
    result = original.check(root, want, schema=SCHEMA)
    result.update(private_variant_rows=[2048], private_full_array_cases=5,
                  private_full_array_pairs=10, native_tail_control_cases=6,
                  native_tail_controls_not_private_qualification=True,
                  rejected_neighbor_bindings_without_output_writes=6)
    return result


if __name__ == '__main__':
    import sys
    import traceback
    root = Path(sys.argv[1])
    want = sys.argv[2]
    out = dict(passed=False, plan_sha256=want)
    try:
        out.update(check(root, want), passed=True)
    except BaseException as exc:
        out.update(error=repr(exc), traceback=traceback.format_exc())
    (root / 'independent-review.json').write_text(json.dumps(out, indent=2) + '\n')
    print(json.dumps(out))
    raise SystemExit(0 if out['passed'] else 1)
