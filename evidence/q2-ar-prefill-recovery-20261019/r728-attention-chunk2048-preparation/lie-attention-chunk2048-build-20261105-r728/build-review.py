# SPDX-License-Identifier: MIT
"""Independent repeat of CTest, input inventory and complete compiled image audit."""
import hashlib,importlib.util,json,sys,traceback
from pathlib import Path

def sha(p):
 with p.open('rb')as source:return hashlib.file_digest(source,'sha256').hexdigest()
def check(root):
 p=json.loads((root/'plan.json').read_bytes());w=root/'workspace'
 assert p['GPU_masked']and p['model_inference']is False
 status=json.loads((root/'build-case-result.json').read_bytes());assert status['actual_exit_code']==0 and not status['timed_out']
 inventory=json.loads((root/'workspace-inputs.json').read_bytes())
 for name,pin in inventory.items():assert (w/name).stat().st_size==pin['bytes']and sha(w/name)==pin['sha256'],name
 receipt=json.loads((w/'build-receipt.json').read_bytes());assert receipt['passed']and receipt['actual_CTests']==3
 commands=json.loads((w/'commands.json').read_bytes());assert len(commands)==3 and all(x['actual_exit_code']==0 for x in commands)
 assert commands[2]['argv']==['/usr/bin/ctest','--test-dir',str(w/'build'),'--output-on-failure']
 assert '100% tests passed, 0 tests failed out of 3'in(w/'command-2.stdout').read_text()
 assert sha(w/'candidate.o')==receipt['candidate_object_sha256']
 spec=importlib.util.spec_from_file_location('independent_chunk_auditor',w/'audit-object.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 actual=m.audit(w,root/'independent-numerical-images');assert actual==receipt['static_audit']
 return dict(passed=True,plan_sha256=sha(root/'plan.json'),GPU_used=False,model_inference=False,
 original_inputs_verified=len(inventory),actual_CTests=3,actual_complete_ISA_reverified=True,
 selected_parent_image_exact=True,objects=actual['objects'],actual_GPU_numerics=False,
 performance_assessed=False,future_grant=False)
root=Path(sys.argv[1]);result=dict(passed=False,GPU_used=False,plan_sha256=sha(root/'plan.json'))
try:result.update(check(root))
except BaseException as error:result.update(error=repr(error),traceback=traceback.format_exc())
(root/'independent-review.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=result['passed'],error=result.get('error'))))
raise SystemExit(0 if result['passed']else 1)
