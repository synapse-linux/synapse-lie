# SPDX-License-Identifier: MIT
"""Independent retained-input, CTest, import and linked-image verification."""
from collections import Counter
import hashlib,json,re,sys,traceback
from pathlib import Path
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(root):
 w=root/'workspace';plan=json.loads((root/'plan.json').read_bytes());assert plan['GPU_masked']and not plan['model_inference']
 inv=json.loads((root/'workspace-inputs.json').read_bytes())
 for n,pin in inv.items():assert sha(w/n)==pin['sha256']and(w/n).stat().st_size==pin['bytes'],n
 c=json.loads((w/'contract.json').read_bytes());r=json.loads((w/'build-receipt.json').read_bytes());assert r['passed']and r['actual_CTests']==18 and not r['numerical_objects_recompiled']and r['executor_object_unchanged']
 for pin in c['retained_link_inputs']:assert sha(pin['path'])==pin['sha256']and Path(pin['path']).stat().st_size==pin['bytes']
 rows=json.loads((w/'commands.json').read_bytes());assert rows and all(x['actual_exit_code']==0 for x in rows)
 ct=(w/'ctest-host-contract.stdout').read_text();assert '100% tests passed out of 18'in ct
 assert sorted(map(int,re.findall(r'^\s*(\d+)/18 Test #\d+:.*Passed',ct,re.M)))==list(range(1,19))
 db=json.loads((w/'build/model/contract/compile_commands.json').read_bytes())
 assert all('--offload-host-only'in x['command']for x in db if' -x hip 'in x['command'])
 assert all(not x['file'].endswith('attention-chunk2048.hip')for x in db)
 sys.path.insert(0,str(w/'tools/qualification'));from hip_codeobjects import extract_codeobjects
 for role,pin in r['binaries'].items():
  path=w/pin['path'];assert sha(path)==pin['sha256']
  images=extract_codeobjects(path,root/('independent-images-'+role));assert len(images)==39
  assert Counter(sha(x)for x in images)==Counter(c['parent_image_sha256'])+Counter([c['candidate_image_sha256']])
 for role,pin in r['archives'].items():assert sha(w/pin['path'])==pin['sha256']
 assert sha(w/'candidate.o')==c['candidate_object_sha256']
 return dict(passed=True,plan_sha256=sha(root/'plan.json'),GPU_used=False,model_inference=False,actual_CTests=18,
 all38_selected_images_exact=True,exact_R730_candidate_imported=True,all_three_frontends_share_same_fatbin=True,
 retained_link_inputs_verified=len(c['retained_link_inputs']),executor_unchanged=True,model_GPU_execution_verified=False,
 model_performance_assessed=False,binaries=r['binaries'],future_grant=False)
root=Path(sys.argv[1]);out=dict(passed=False,plan_sha256=sha(root/'plan.json'),GPU_used=False)
try:out.update(check(root))
except BaseException as error:out.update(error=repr(error),traceback=traceback.format_exc())
(root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(dict(passed=out['passed'],error=out.get('error'))));raise SystemExit(0 if out['passed']else 1)
