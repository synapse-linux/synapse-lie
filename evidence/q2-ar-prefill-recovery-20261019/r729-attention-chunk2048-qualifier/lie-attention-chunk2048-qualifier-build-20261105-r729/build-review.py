# SPDX-License-Identifier: MIT
"""Independent hashes, actual CTest records and whole imported numerical images."""
import hashlib,json,re,sys,traceback
from pathlib import Path

def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(root):
 w=root/'workspace';plan=json.loads((root/'plan.json').read_bytes());assert plan['GPU_masked']and not plan['model_inference']
 inventory=json.loads((root/'workspace-inputs.json').read_bytes())
 for name,pin in inventory.items():assert sha(w/name)==pin['sha256']and(w/name).stat().st_size==pin['bytes'],name
 receipt=json.loads((w/'build-receipt.json').read_bytes());assert receipt['passed']and not receipt['numerical_objects_recompiled']
 rows=json.loads((w/'commands.json').read_bytes());assert len(rows)==4 and all(x['actual_exit_code']==0 for x in rows)
 ctest=(w/'command-2.stdout').read_text();assert '100% tests passed out of 7'in ctest
 assert sorted(map(int,re.findall(r'^\s*(\d)/7 Test #\d:.*Passed',ctest,re.M)))==list(range(1,8))
 commands=json.loads((w/'build/compile_commands.json').read_bytes())
 hip=[row for row in commands if row['file'].endswith('.cpp')and ' -x hip 'in row['command']]
 assert len(hip)==2 and all(row['file'].endswith('/generated/attention-chunk2048-gpu.cpp')for row in hip)
 assert not any(row['file'].endswith('.hip')for row in commands),'Numerical source recompiled'
 sys.path.insert(0,str(w/'tools/qualification'));from hip_codeobjects import extract_codeobjects
 contract=json.loads((w/'contract.json').read_bytes());expected=set(contract['expected_image_sha256'].values())
 for mode,record in receipt['binaries'].items():
  binary=w/record['path'];assert sha(binary)==record['sha256']
  images=extract_codeobjects(binary,root/('independent-images-'+mode));assert len(images)==2
  assert {sha(path)for path in images}==expected
 for name,digest in contract['objects_sha256'].items():assert sha(w/name)==digest
 return dict(passed=True,plan_sha256=sha(root/'plan.json'),GPU_used=False,model_inference=False,
  actual_CTests=7,all_inputs_verified=len(inventory),no_numerical_recompilation=True,
  full_images_verified_twice=True,binaries=receipt['binaries'],build_info=receipt['build_info'],
  actual_GPU_numerics=False,operator_performance_assessed=False,future_grant=False)
root=Path(sys.argv[1]);out=dict(passed=False,plan_sha256=sha(root/'plan.json'),GPU_used=False)
try:out.update(check(root))
except BaseException as error:out.update(error=repr(error),traceback=traceback.format_exc())
(root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(dict(passed=out['passed'],error=out.get('error'))))
raise SystemExit(0 if out['passed']else 1)
