# SPDX-License-Identifier: MIT
"""Independent source, complete ABI/function and linked-image reinspection."""
import hashlib,importlib.util,json,sys,traceback
from pathlib import Path
import xml.etree.ElementTree as ET
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def check(root):
 w=root/'workspace';p=read(root/'plan.json');assert p['GPU_masked']and not p['model_inference']
 inv=read(root/'workspace-inputs.json')
 for n,r in inv.items():assert (w/n).stat().st_size==r['bytes']and sha(w/n)==r['sha256'],n
 case=read(root/'build-case-result.json');assert case['actual_exit_code']==0 and not case['timed_out']
 r=read(w/'build-receipt.json');assert r['passed']and r['actual_CTests']==10 and not r['selected_control_recompiled']and r['numerical_translation_units_compiled']==1
 assert len(r['commands'])==6 and all(x['actual_exit_code']==0 for x in r['commands'])
 for stem,count in [('numerical-CTest',3),('qualifier-CTest',7)]:
  rows=ET.parse(w/(stem+'.xml')).getroot().findall('testcase')
  assert len(rows)==count and all(x.get('status','run')=='run'and not any(x.find(k)is not None for k in ('failure','error','skipped'))for x in rows)
 sys.path.insert(0,str(w/'tools/qualification'))
 spec=importlib.util.spec_from_file_location('independent_isa',w/'tools/qualification/attention-uniform-keys-audit.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 a=m.audit(w,root/'independent-numerical-images');assert a==r['static_audit']
 from hip_codeobjects import extract_codeobjects
 from amdgpu_function_isa import function_extent
 for mode,b in r['binaries'].items():
  binary=w/b['path'];assert sha(binary)==b['sha256']and binary.stat().st_size==b['bytes']
  images=extract_codeobjects(binary,root/('independent-linked-images-'+mode));assert len(images)==2
  assert {sha(p)for p in images}=={v['sha256']for v in r['loaded_images'].values()}
  for role,data in a['objects'].items():
   image=next(p for p in images if sha(p)==data['image_sha256'])
   for f in data['functions'].values():assert hashlib.sha256(function_extent(image,f['symbol'])[2]).hexdigest()==f['code_sha256']
 assert read(w/'masked-build-info.stdout')==r['build_info']
 return dict(passed=True,GPU_used=False,model_inference=False,actual_CTests=10,
  original_inputs_verified=len(inv),actual_complete_images_reverified=True,
  actual_GPU_numerics=False,performance_assessed=False,future_grant=False)
if __name__=='__main__':
 root=Path(sys.argv[1]);r=dict(passed=False,GPU_used=False,plan_sha256=sha(root/'plan.json'))
 try:r.update(check(root))
 except BaseException as e:r.update(error=repr(e),traceback=traceback.format_exc())
 (root/'independent-review.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(dict(passed=r['passed'],error=r.get('error'))));raise SystemExit(0 if r['passed']else 1)
