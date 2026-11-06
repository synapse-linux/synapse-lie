# SPDX-License-Identifier: MIT
"""Independent current-archive, C17 contract, exact device and client reinspection."""
from collections import Counter
import hashlib,json,subprocess,sys,traceback
from pathlib import Path
import xml.etree.ElementTree as ET
read=lambda p:json.loads(Path(p).read_bytes())
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check_commands(rows):
 expected=['bind-exact-device-handle-objects','configure-host-contract','build-host-contract','ctest-host-contract',
 'compile-private-submit','compile-private-residency','compile-private-proxy','copy-owned-model-archive',
 'bind-shared-C17-and-imported-device']
 for role in ('bench','server','captured'):expected+=['link-private-'+role,'masked-private-'+role,'extract-complete-fatbin-'+role]
 assert isinstance(rows,list)and len(rows)==18
 assert [a['label']for a in rows]==expected
 assert all(type(a['actual_exit_code'])is int and a['actual_exit_code']==0 for a in rows)
 return True

def check(root):
 w=root/'workspace';p=read(root/'plan.json');assert p['GPU_masked']and not p['model_inference']
 for n,pin in read(root/'workspace-inputs.json').items():assert sha(w/n)==pin['sha256']and(w/n).stat().st_size==pin['bytes'],n
 c=read(w/'contract.json');r=read(w/'build-receipt.json')
 assert r['passed']and r['actual_CTests']==19 and not r['numerical_objects_recompiled']and r['executor_object_unchanged']and r['current_selected_parent']=='R757'
 commands=read(w/'commands.json');check_commands(commands)
 for a in c['retained_link_inputs']:assert sha(a['path'])==a['sha256']and Path(a['path']).stat().st_size==a['bytes']
 cases=ET.parse(w/'host-contract.xml').getroot().findall('testcase')
 assert len(cases)==19 and len({a.attrib['name']for a in cases})==19 and all(a.get('status','run')=='run'and not any(a.find(k)is not None for k in ('failure','error','skipped'))for a in cases)
 db=read(w/'build/model/contract/compile_commands.json')
 assert all('--offload-host-only'in a['command']for a in db if ' -x hip 'in a['command'])
 assert not any(Path(a['file']).name in ('attention-uniform-keys.hip','executor.cpp')for a in db)
 sys.path.insert(0,str(w/'tools/qualification'));from hip_codeobjects import extract_codeobjects
 from amdgpu_function_isa import function_extent
 bound=w/r['bound_object']['path'];assert sha(bound)==r['bound_object']['sha256']
 images=extract_codeobjects(bound,audit_output/'independent-bound-images');assert len(images)==1 and sha(images[0])==c['candidate_image_sha256']
 for symbol,want in c['candidate_function_sha256'].items():assert hashlib.sha256(function_extent(images[0],symbol)[2]).hexdigest()==want
 original=Path(c['parent_archive_path']);archive=w/r['archives']['model']['path'];assert sha(archive)==r['archives']['model']['sha256']
 names=subprocess.check_output(['/usr/bin/ar','t',str(original)],text=True).splitlines()
 actual=subprocess.check_output(['/usr/bin/ar','t',str(archive)],text=True).splitlines();assert actual==names+r['additional_members']
 assert r['only_replaced_member']=='qwen_attention_tagged_submit.c.o'
 for name in names:
  if name!=r['only_replaced_member']:assert subprocess.check_output(['/usr/bin/ar','p',str(original),name])==subprocess.check_output(['/usr/bin/ar','p',str(archive),name]),name
 for role,pin in r['binaries'].items():
  path=w/pin['path'];assert sha(path)==pin['sha256']and path.stat().st_size==pin['bytes']
  images=extract_codeobjects(path,audit_output/('independent-images-'+role));assert len(images)==40
  assert Counter(sha(a)for a in images)==Counter(c['parent_image_sha256'])+Counter([c['candidate_image_sha256']])
 assert sha(w/'candidate.o')==c['candidate_object_sha256']and sha(w/'control-tagged.o')==c['control_object_sha256']
 return dict(passed=True,plan_sha256=sha(root/'plan.json'),GPU_used=False,model_inference=False,actual_CTests=19,
  all39_selected_images_exact=True,exact_R777_candidate_imported=True,all_three_frontends_share_same_fatbin=True,
  retained_link_inputs_verified=len(c['retained_link_inputs']),executor_unchanged=True,all_other_archive_members_reverified=True,
  model_GPU_execution_verified=False,model_performance_assessed=False,binaries=r['binaries'],future_grant=False)
if __name__=='__main__':
 root=Path(sys.argv[1]);out=dict(passed=False,plan_sha256=sha(root/'plan.json'),GPU_used=False)
 try:out.update(check(root))
 except BaseException as e:out.update(error=repr(e),traceback=traceback.format_exc())
 (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(dict(passed=out['passed'],error=out.get('error'))));raise SystemExit(0 if out['passed']else 1)
