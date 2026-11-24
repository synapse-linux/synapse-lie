# SPDX-License-Identifier: MIT
"""Independent masked link/actual CTest/immutable image and archive review."""
import json,hashlib,sys,traceback,xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
read=lambda p:json.loads(Path(p).read_bytes())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(root):
 w=root/'workspace';b=w/'build';c=read(w/'contract.json');p=read(w/'parent-build-receipt.json');r=read(b/'build-receipt.json')
 assert read(root/'build-case-result.json')['actual_exit_code']==0
 for name,row in read(root/'workspace-inputs.json').items():assert sha(w/name)==row['sha256']
 for row in c['retained_link_inputs']:assert sha(row['path'])==row['sha256']
 assert r['passed'] and r['actual_CTests']==31 and r['model_numerical_HIP_units_compiled']==0
 assert r['actual_C17_units']==10 and r['actual_host_only_HIP_units']==2 and r['symmetric_real_owner_path']
 assert r['numerical_leaf_wrap']=='lie_hip_qwen_q8_cu_mode_enqueue'
 assert r['current_HTTP_context_fix_preserved'] and sha(c['qualified_HTTP_response_object']['path'])==c['qualified_HTTP_response_object']['sha256']
 tests=ET.parse(b/'tests.xml').getroot().findall('.//testcase')
 expected={'q8-hint-model-actual-key'}|{f'q8-hint-model-{m}-{s}-{f}'for m in ['normal','sanitized']for s in ['unset','0','1','invalid','empty']for f in ['ready','failed-parent','failed-hint']}
 assert len(tests)==31 and {x.get('name')for x in tests}==expected and all(x.find(t)is None for x in tests for t in ['failure','error','skipped'])
 assert r['commands']==read(b/'commands.json') and all(x['actual_exit_code']==0 for x in r['commands'])
 sys.path.insert(0,str(w/'tools/qualification'))
 from hip_codeobjects import extract_codeobjects
 bound=extract_codeobjects(b/'q8-weight-hint-bound.o',root/'independent-bound-images');assert len(bound)==1 and sha(bound[0])==c['candidate_image_sha256']
 for role,row in r['binaries'].items():
  f=w/row['path'];assert sha(f)==row['sha256']
  images=extract_codeobjects(f,root/('independent-'+role+'-images'))
  assert Counter(sha(x)for x in images)==Counter(c['parent_image_sha256'])+Counter([c['candidate_image_sha256']])
 assert set(r['binaries'])=={'bench','server','captured'}
 return dict(passed=True,actual_CTests=31,model_numerical_HIP_units_compiled=0,all39_parent_images_and_new_hint_exact=True,
  all_original_archives_unchanged=True,same_shared_C17_link_for_three_clients=True,actual_loaded_module_verified=False,
  model_selection_verified=False,model_performance_measured=False,GPU_used=False,model_inference=False,
  normal_default_changed=False,future_grant=False,binaries=r['binaries'])
if __name__=='__main__':
 root=Path(sys.argv[1]);r=dict(passed=False)
 try:r=check(root);code=0
 except BaseException as e:r.update(error=repr(e),traceback=traceback.format_exc());code=1
 r['plan_sha256']=sha(root/'plan.json');(root/'independent-review.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r));raise SystemExit(code)
