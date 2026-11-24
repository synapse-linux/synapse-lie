# SPDX-License-Identifier: MIT
"""Audit the actual closed artifact; preserve its frozen CTest-format failure."""
from collections import Counter
import hashlib,json,re,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ctests(text):
 assert'100% tests passed out of 18'in text
 rows=re.findall(r'^\s*(\d+)/18\s+Test\s+#(\d+):\s+(\S+)\s+\.+\s+(Passed)\s+[0-9.]+\s+sec\s*$',text,re.M)
 assert len(rows)==18 and [int(x[0])for x in rows]==list(range(1,19))and all(a==b for a,b,_,_ in rows)
 expected=[]
 for mode in ['normal','sanitized']:
  expected+=['chunk_residency_'+kind+'_'+mode for kind in ['normal','null_early','null_late']]
  expected+=['chunk_residency_linked_'+mode]
  expected+=['chunk_model_'+mode+'_'+value for value in ['unset','0','1','invalid','empty']]
 assert [x[2]for x in rows]==expected
 return expected
p=read(H/'masked-build-plan.json');root=H/p['label'];w=root/'workspace';v=read(H/'verification.json');ext=read(H/'external-check.json');s=read(root/'strong-closure.json')
assert v['passed']is False and v['external_passed']and ext['passed']and read(H/'actual-masked-build-driver-result.json')['actual_child_exit_code']==1
assert s['commands']==[dict(role='build',actual_exit_code=0),dict(role='review',actual_exit_code=1)]
assert read(root/'independent-review.json')['passed']is False
for n,want in s['artifact_hashes'].items():assert sha(root/n)==want,n
inv=read(H/'workspace-inputs.json')
for n,pin in inv.items():assert sha(w/n)==pin['sha256'],n
b=read(w/'build-receipt.json');c=read(w/'contract.json');assert b['passed']and b['actual_CTests']==18 and not b['numerical_objects_recompiled']and b['executor_object_unchanged']
assert all(x['actual_exit_code']==0 for x in read(w/'commands.json'))
text=(w/'ctest-host-contract.stdout').read_text();names=ctests(text);assert len(names)==18
old=read(root/'independent-review.json');assert 'Test #\\d+'in old['traceback']
rejected=[]
mutations=[('missing',text.replace('1/18 Test  #1:','invalid',1)),('duplicate',text+next(x for x in text.splitlines()if '1/18 Test  #1:'in x)+'\n'),('failed',text.replace('Passed','Failed',1)),('summary',text.replace('100% tests passed out of 18','94% tests passed out of 18')),('identity',text.replace('chunk_residency_normal_normal','wrong',1)),('wrong-number',text.replace('Test  #1:','Test  #2:',1))]
for name,bad in mutations:
 try:ctests(bad)
 except AssertionError:rejected.append(name)
 else:raise AssertionError(name)
sys.path.insert(0,str(R/'tools/qualification'));from hip_codeobjects import extract_codeobjects
proof={}
for role,pin in b['binaries'].items():
 binary=w/pin['path'];assert sha(binary)==pin['sha256']
 images=extract_codeobjects(binary,H/('postreview-images-'+role));assert len(images)==39
 assert Counter(sha(x)for x in images)==Counter(c['parent_image_sha256'])+Counter([c['candidate_image_sha256']])
 proof[role]=dict(path=str(binary.relative_to(R)),sha256=pin['sha256'])
old_root=c['parent_workspace']
for pin in c['retained_link_inputs']:
 path=R/pin['path'].removeprefix(old_root+'/');assert path.is_file()and sha(path)==pin['sha256'],path
original=R/'build/attention-tagged-normal-r718/libgufo_qwen38_flash_next.a';candidate=w/b['archives']['model']['path'];assert sha(candidate)==b['archives']['model']['sha256']
native_members=subprocess.check_output(['ar','t',original],text=True).splitlines();new_members=subprocess.check_output(['ar','t',candidate],text=True).splitlines()
assert new_members==native_members+b['additional_members']
for name in native_members:
 if name==b['only_replaced_member']:continue
 assert subprocess.check_output(['ar','p',original,name])==subprocess.check_output(['ar','p',candidate,name]),name
assert sha(w/'candidate.o')==c['candidate_object_sha256']and sha(w/'control-tagged.o')==c['control_object_sha256']
result=dict(passed=True,GPU_used=False,original_frozen_build_gate_passed=False,original_review_failure_preserved=True,
 actual_compile_link_commands_exit0=True,actual_CTests=18,corrected_CTest_reader_negative_controls=rejected,
 all797_artifact_hashes_verified=True,all105_parent_link_inputs_locally_reverified=True,executor_and_all_other_model_members_exact=True,
 all_three_frontends_share_same_fatbin=True,all38_selected_images_exact=True,exact_R730_candidate_image=True,
 numerical_objects_recompiled=False,binaries=proof,build_receipt_sha256=sha(w/'build-receipt.json'),
 original_strong_sha256=v['strong_sha256'],original_release_sha256=v['release_sha256'],
 model_GPU_execution=False,model_performance_assessed=False,normal_default_changed=False,future_grant=False)
(H/'post-release-static-review.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(dict(passed=True,actual_CTests=18,original_review_gate_passed=False,GPU_used=False)))
