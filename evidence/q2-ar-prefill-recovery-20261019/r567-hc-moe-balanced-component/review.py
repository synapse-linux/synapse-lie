# SPDX-License-Identifier: MIT
"""Full HC arrays/FP64 and exact loaded images for the balanced producer."""
import importlib.util
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module
images=load('qualified_HC_images',HERE/'review-hc-moe-issue-fence-window.py')
loaded_images=images.loaded_images
def check(root,expected):
    root=Path(root);p=json.loads((root/'plan.json').read_text())
    assert p['schema']=='synapse-lie.hc-moe-balanced.v1'
    numerical=load('balanced_full_arrays',root/'review-hc-moe-balanced.py')
    return {**numerical.check(root,expected),**loaded_images(root)}
if __name__=='__main__':
    root=Path(sys.argv[1]);expected=sys.argv[2]
    result=dict(passed=False,plan_sha256=expected,model_inference=False,quality_assessed=False,performance_assessed=False)
    try:result.update(check(root,expected),passed=True,performance_assessed=True)
    except Exception as error:result['error']=repr(error)
    (root/'independent-review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result));raise SystemExit(0 if result['passed']else 1)
