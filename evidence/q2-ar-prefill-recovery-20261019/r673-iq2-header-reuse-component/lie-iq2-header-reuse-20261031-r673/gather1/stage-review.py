# SPDX-License-Identifier: MIT
"""Explicit header-reuse identity over the original complete numerical oracle."""
import importlib.util
import json
from pathlib import Path
import sys
import traceback

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('same_feature_scope_reader',
    HERE/'review-iq2-feature-wave-output.py')
scope=importlib.util.module_from_spec(spec);spec.loader.exec_module(scope)

def check(root,want):
    gather=scope.gather_scope(root,want)
    return scope.feature.check(root,want,control_features=128,gather=gather,
        same_feature_variant='header-reuse')

# Same reached 128/64 roles, exact grids and signed closure; not a speed oracle.
profile=scope.profile

if __name__=='__main__':
    root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want),passed=True)
    except BaseException as error:out.update(error=repr(error),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items()if k not in('numerics','timing')}))
    raise SystemExit(0 if out['passed']else 1)
