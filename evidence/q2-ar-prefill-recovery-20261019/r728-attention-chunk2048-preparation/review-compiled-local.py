# SPDX-License-Identifier: MIT
"""Re-audit actual compiled bytes; retain the incorrect hidden-argument failure."""
import hashlib,importlib.util,json,re,shutil,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as source:return hashlib.file_digest(source,'sha256').hexdigest()
p=read(H/'masked-build-plan.json');v=read(H/'verification.json');root=H/p['label'];w=root/'workspace'
assert v['passed']is False and v['external_passed']and read(H/'external-check.json')['passed']
strong=read(root/'strong-closure.json');release=read(root/'release.json')
assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==v['release_sha256']
for name,digest in strong['artifact_hashes'].items():assert sha(root/name)==digest,name
commands=read(w/'commands.json');assert len(commands)==3 and all(x['actual_exit_code']==0 for x in commands)
ctest=(w/'command-2.stdout').read_text()
assert '100% tests passed out of 3'in ctest
assert sorted(re.findall(r'^\s*(\d)/3 Test #\d:.*Passed',ctest,re.M))==['1','2','3']
spec=importlib.util.spec_from_file_location('post_release_chunk_audit',H/'audit-object-postreview.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
a=m.audit(w,H/'postreview-images')
B=R/'build/attention-chunk2048-r728';B.mkdir(exist_ok=False)
for name in ['candidate.o','control-tagged.o']:shutil.copyfile(w/name,B/name)
result=dict(passed=True,CPU_only=True,GPU_used=False,actual_CTests=3,
 original_frozen_build_gate_passed=False,original_failure_preserved=True,
 compile_link_tests_all_exit0=True,independent_post_release_static_review=True,
 artifact_hashes_verified=len(strong['artifact_hashes']),whole_parent_image_exact=True,
 static_audit=a,objects={name:dict(path=str((B/name).relative_to(R)),sha256=sha(B/name))for name in ['candidate.o','control-tagged.o']},
 actual_GPU_numerics=False,actual_operator_timing=False,normal_selected='R718',future_grant=False)
(H/'post-release-static-review.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,actual_CTests=3,
 resources={role:{phase:{k:row['full_metadata'][k]for k in ['.vgpr_count','.group_segment_fixed_size','.private_segment_fixed_size','.kernarg_segment_size']}for phase,row in a['objects'][role]['functions'].items()}for role in ['parent','candidate']})))
