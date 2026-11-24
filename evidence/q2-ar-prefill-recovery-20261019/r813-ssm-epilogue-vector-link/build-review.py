# SPDX-License-Identifier: MIT
"""Independent complete client/embedded-image/input review; no device execution."""
import hashlib,importlib.util,json,sys,traceback
from pathlib import Path
def check(root):
    W=root/'workspace';sys.path.insert(0,str(W/'tools/qualification'))
    s=importlib.util.spec_from_file_location('link',W/'tools/qualification/ssm-epilogue-vector-link.py')
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);m.inputs(W)
    case=m.read(root/'build-case-result.json');assert case['actual_exit_code']==0 and not case['timed_out']
    receipt=m.read(W/'build/build-receipt.json')
    assert receipt['passed']and receipt['new_numerical_compilations']==0 and receipt['actual_host_compilations']==2
    assert receipt['actual_new_CTests']==1 and receipt['retained_actual_CTests']==4 and not receipt['sentinel_linked']
    images=m.inspect(W,root/'independent-linked-images')
    for role,row in images.items():
        old=receipt['exact_linked_images'][role]
        for k in ('expected_image_sha256','expected_image_bytes','reached_symbol','function_sha256','function_bytes'):
            assert row[k]==old[k],k
    return dict(passed=True,plan_sha256=hashlib.sha256((root/'plan.json').read_bytes()).hexdigest(),
        new_numerical_compilations=0,actual_host_compilations=2,actual_new_CTests=1,
        retained_actual_CTests=4,complete_linked_images_verified=True,sentinel_linked=False,
        GPU_used=False,model_inference=False,performance_measured=False,future_grant=False,
        binary=receipt['binary'],symbols=receipt['symbols'])
if __name__=='__main__':
    root=Path(sys.argv[1])
    try:out=check(root);code=0
    except BaseException as exc:
        out=dict(passed=False,error=repr(exc),traceback=traceback.format_exc(),GPU_used=False,
            plan_sha256=hashlib.sha256((root/'plan.json').read_bytes()).hexdigest(),future_grant=False);code=1
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out));raise SystemExit(code)
