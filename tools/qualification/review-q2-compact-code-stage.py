# SPDX-License-Identifier: MIT
"""Private compact raw-code LDS scope; original encoded-Q2 full-array oracle."""
import importlib.util,json,sys,traceback
from pathlib import Path
spec=importlib.util.spec_from_file_location('original_q2_review',Path(__file__).with_name('review-q2-code-reuse.py'))
original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
IMAGE_HASHES={'parent': '3d45f57e1e23919b0c0fd2dd6cf82bee7b94a9d7fa86d303b74bd814b4f6a4d0', 'candidate': '35816dc1e0ae43aa69b03dfef26e0e73e5ba89cc48b2337201aec40db4f26d76'}
def check(root,want):
    return original.check(root,want,schema='synapse-lie.q2-compact-code-stage.v1',operator='q2-compact-code-stage',image_hashes=IMAGE_HASHES)
if __name__=='__main__':
    root=Path(sys.argv[1]);result=dict(passed=False)
    try:result.update(check(root,sys.argv[2]))
    except BaseException as error:result.update(error=repr(error),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
    raise SystemExit(0 if result['passed']else 1)
