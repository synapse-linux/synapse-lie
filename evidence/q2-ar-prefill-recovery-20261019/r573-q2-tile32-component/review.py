# SPDX-License-Identifier: MIT
"""Frozen entry to the complete-array and actual-image Q2 operator reader."""
import importlib.util
import json
from pathlib import Path
import sys
spec=importlib.util.spec_from_file_location('tile32_full_reader',Path(__file__).with_name('review-q2-tile32.py'))
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
check=module.check
if __name__=='__main__':
    root=Path(sys.argv[1]);expected=sys.argv[2]
    result=dict(passed=False,plan_sha256=expected,actual_GPU_launch_proven=False,model_inference=False,quality_assessed=False,model_performance_assessed=False)
    try:result.update(check(root,expected))
    except Exception as error:result['error']=repr(error)
    (root/'independent-review.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(passed=result['passed'],error=result.get('error'))));raise SystemExit(0 if result['passed']else 1)
