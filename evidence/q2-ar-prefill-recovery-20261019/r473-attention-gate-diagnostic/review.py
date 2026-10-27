# SPDX-License-Identifier: MIT
import hashlib,importlib.util,json,sys
from pathlib import Path
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
spec=importlib.util.spec_from_file_location('attention_saved_reader',Path(__file__).with_name('review-attention-fixed-shape.py'));attn=importlib.util.module_from_spec(spec);spec.loader.exec_module(attn)
def check(r,want):
 assert sha(r/'plan.json')==want;p=json.loads((r/'plan.json').read_text())
 for n,d in p['staged_sha256'].items():assert sha(r/n)==d,n
 c=json.loads((r/'fixture-exit.json').read_text())
 assert c['actual_exit_code']==0 and c['argv']==[str(r/'fixture'),'--qualify',str(r/'arrays.bin.gz')]
 result=attn.review(r/'arrays.bin.gz',r/'fixture.jsonl',r/'literal-reference.bin',r/'component.json',r)
 assert result['passed']and result['full_native_candidate_output_pairs']==14
 return dict(passed=True,plan_sha256=want,component=result,quality_assessed=False,normal_default_changed=False,future_grant=False)
if __name__=='__main__':
 r=Path(sys.argv[1]);result=check(r,sys.argv[2]);(r/'independent-review.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
