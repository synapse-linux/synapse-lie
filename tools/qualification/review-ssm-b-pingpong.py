# SPDX-License-Identifier: MIT
"""Alternate B-panel lifetime identity over the original full SSM oracle."""
import importlib.util,json,sys,traceback
from pathlib import Path
spec=importlib.util.spec_from_file_location('ssm_original_oracle',Path(__file__).with_name('review-ssm-register-b.py'))
original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
def check(root,want):
    return original.check(root,want,schema='synapse-lie.ssm-b-pingpong-component.v1')
if __name__=='__main__':
    root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want),passed=True)
    except BaseException as exc:out.update(error=repr(exc),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out));raise SystemExit(0 if out['passed']else 1)
