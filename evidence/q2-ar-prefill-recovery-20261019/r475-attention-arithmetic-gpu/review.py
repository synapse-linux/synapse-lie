# SPDX-License-Identifier: MIT
import hashlib,importlib.util,json,sys
from pathlib import Path
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
spec=importlib.util.spec_from_file_location('reader',Path(__file__).with_name('review-attention-wmma-arithmetic.py'));reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
def check(r,want):
 assert sha(r/'plan.json')==want;p=json.loads((r/'plan.json').read_text())
 for n,d in p['staged_sha256'].items():assert sha(r/n)==d,n
 c=json.loads((r/'fixture-exit.json').read_text())
 assert c['actual_exit_code']==0 and c['argv']==[str(r/'fixture'),str(r/'arithmetic.bin')]
 assert json.loads((r/'fixture.jsonl').read_text())==dict(diagnostic_completed=True,synthetic=True,model_inference=False,performance_assessed=False,numerical_qualification_claimed=False,kernels=3,WMMA_checkpoints=160)
 images=json.loads((r/'loaded-codeobjects.json').read_text());assert images['passed']and images['memory_objects_observed']>=1 and len(images['targets'])==1
 assert(r/'expected-parent.hsaco').read_bytes()==(r/'loaded-parent-storage.hsaco').read_bytes()
 result=reader.analyze((r/'arithmetic.bin').read_bytes())
 return dict(passed=True,diagnostic_only=True,plan_sha256=want,component=result,quality_assessed=False,numerical_qualification_claimed=False,normal_default_changed=False,loaded_image_sha256=sha(r/'loaded-parent-storage.hsaco'),future_grant=False)
if __name__=='__main__':
 r=Path(sys.argv[1]);result=check(r,sys.argv[2]);(r/'independent-review.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
