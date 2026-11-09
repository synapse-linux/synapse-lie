# SPDX-License-Identifier: MIT
"""Review source/case custody, then call the unchanged qualified F32 reviewer."""
import hashlib,json,sys
from pathlib import Path

root=Path(sys.argv[1]).resolve();workspace=root/'workspace'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
plan=json.loads((root/'plan.json').read_bytes())
case=json.loads((root/'build-case-result.json').read_bytes())
assert type(case['actual_exit_code'])is int and case['actual_exit_code']==0
assert case['timed_out']is False and case['GPU_masked']is True
assert case['model_inference']is False and case['future_grant']is False
assert case['argv']==[sys.executable,'-B',str(workspace/'tools/qualification/qwen_f32_stack_build.py'),str(workspace)]
manifest=json.loads((root/'workspace-inputs.json').read_bytes())
for name,pin in manifest.items():
 path=workspace/name
 assert path.resolve().is_relative_to(workspace)and not path.is_symlink()
 assert path.stat().st_size==pin['bytes']and sha(path)==pin['sha256']
sys.path.insert(0,str(workspace/'tools/qualification'))
import qwen_f32_stack_build_review as reviewer
result=reviewer.review(workspace)
assert result['passed']and result['plan_sha256']==sha(root/'plan.json')
result['outer_case_sha256']=sha(root/'build-case-result.json')
result['source_manifest_sha256']=sha(root/'workspace-inputs.json')
with(root/'independent-review.json').open('x')as out:json.dump(result,out,indent=2);out.write(chr(10))
print(json.dumps(dict(passed=True,model_inference=False,GPU_used=False,future_grant=False)))
