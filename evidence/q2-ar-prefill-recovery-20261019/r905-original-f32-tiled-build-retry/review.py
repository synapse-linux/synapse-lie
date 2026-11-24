# SPDX-License-Identifier: MIT
"""Independent masked build inventory; no model execution or speed gate."""
from collections import Counter
import hashlib,importlib.util,json,os,sys
from pathlib import Path
root=Path(sys.argv[1]);read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=dict(passed=False,future_grant=False)
try:
 p=read(root/'plan.json');b=read(root/'build-result.json');assert b['passed']
 assert all(os.environ.get(x)=='-1'for x in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
 for name,pin in p['staged_sha256'].items():assert sha(root/name)==pin,name
 commands=read(root/'build/commands.json');assert len(commands)==6 and all(x['actual_exit_code']==0 for x in commands)
 spec=importlib.util.spec_from_file_location('independent_codeobject_reader',root/'hip_codeobjects.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 images=m.extract_codeobjects(root/'build/f32_projection.o',root/'review-new-images');assert len(images)==1 and sha(images[0])==b['new_image_sha256']
 for role,x in b['clients'].items():
  path=Path(x['path']);assert path==root/'build'/p['built_clients'][role]and sha(path)==x['sha256']
  images=m.extract_codeobjects(path,root/('review-'+role+'-images'))
  assert Counter(sha(i)for i in images)==Counter(p['parent_image_sha256'][role]+[b['new_image_sha256']])
 for group,pins in b['actual_header_and_link_dependency_sha256'].items():
  assert pins and all(sha(Path(name))==pin for name,pin in pins.items()),group
 assert b['compile_units']==b['client_links']==2 and b['old_archives_rewritten']is False
 r.update(passed=True,plan_sha256=sha(root/'plan.json'),new_image_sha256=b['new_image_sha256'],
  original_numerical_images_preserved=True,new_numerical_images=1,compile_units=2,client_links=2,
  GPU_masked=True,model_inference=False,actual_GPU_launch=False,numerical_GPU_qualified=False,
  speed_measured=False,normal_default_changed=False)
except BaseException as error:r['error']=repr(error)
(root/'independent-review.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r))
raise SystemExit(0 if r['passed']else 1)
