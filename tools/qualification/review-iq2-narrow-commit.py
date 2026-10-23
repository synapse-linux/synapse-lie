# SPDX-License-Identifier: MIT
"""Independent BN64 full-array review; reuse the established IQ2 protocol."""
import importlib.util
import json
from pathlib import Path
import sys

spec = importlib.util.spec_from_file_location(
    'iq2_arrays', Path(__file__).with_name('review-iq2-halfwave.py'))
shared = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shared)

if __name__ == '__main__':
    root, expected = Path(sys.argv[1]), sys.argv[2]
    result = dict(passed=False, plan_sha256=expected, model_inference=False,
                  quality_assessed=False, performance_assessed=True)
    try:
        result.update(shared.check(root, expected,
                      schema='synapse-lie.iq2-direct-commit-narrow.v1'), passed=True)
    except Exception as error:
        result['error'] = repr(error)
    (root / 'independent-review.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
    raise SystemExit(0 if result['passed'] else 1)
