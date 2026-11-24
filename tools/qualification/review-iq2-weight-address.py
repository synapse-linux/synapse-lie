# SPDX-License-Identifier: MIT
"""Explicit address-reader identity over unchanged full numerical/graph oracles."""
import importlib.util,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('same_feature_address_scope',HERE/'review-iq2-feature-wave-output.py')
scope=importlib.util.module_from_spec(spec);spec.loader.exec_module(scope)
def check(root,want):
    root=Path(root);gather=scope.gather_scope(root,want)
    plan=json.loads((root/'plan.json').read_bytes());mode=plan['address_mode']
    scope.feature.require(type(mode)is str and mode in('global32','buffer32'),'Unknown original-IQ2 address reader')
    scope.feature.require(plan['operator']=='iq2-feature-weight-'+mode+'-real','Address operator differs')
    needle='RoutedIq2Weight'+('Global32'if mode=='global32'else'Buffer32')+'Kernel'
    scope.feature.require(needle in plan['symbols']['candidate'],'Wrong address numerical symbol')
    return scope.feature.check(root,want,control_features=128,gather=gather,same_feature_variant='weight-'+mode)
profile=scope.profile
if __name__=='__main__':
    import sys,traceback
    root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want),passed=True)
    except BaseException as error:out.update(error=repr(error),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items()if k not in('numerics','timing')}));raise SystemExit(0 if out['passed']else 1)
