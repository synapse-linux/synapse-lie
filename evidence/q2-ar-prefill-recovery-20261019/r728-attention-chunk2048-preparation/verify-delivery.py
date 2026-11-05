# SPDX-License-Identifier: MIT
"""Check the delivered private implementation and actual evidence boundaries."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as s:return hashlib.file_digest(s,'sha256').hexdigest()
v=read(H/'verification.json');post=read(H/'post-release-static-review.json');p=read(H/'masked-build-plan.json');root=H/p['label']
assert v['passed']is False and v['external_passed']and read(H/'external-check.json')['passed']
assert read(H/'actual-masked-build-driver-result.json')['actual_child_exit_code']==1
assert post['passed']and post['actual_CTests']==3 and post['original_frozen_build_gate_passed']is False
assert post['compile_link_tests_all_exit0'] and post['independent_post_release_static_review']
assert read(H/'local-checks.json')['normal_and_ASan_UBSan_LSan_passed']
assert read(H/'local-tests-r2-thermal/result.json')['exit_code']==0
assert read(H/'post-review-r2-thermal/result.json')['exit_code']==0
assert read(H/'masked-build-method-checks.json')['passed']
assert read(H/'masked-build-method-checks.json')['refused_mutations']==48
strong=read(root/'strong-closure.json')
for name,digest in strong['artifact_hashes'].items():assert sha(root/name)==digest,name
for name,pin in read(H/'workspace-inputs.json').items():assert sha(root/'workspace'/name)==pin['sha256']
for name,row in post['objects'].items():assert sha(R/row['path'])==row['sha256']
changes={}
for phase in ['early','late']:
 a,b=(post['static_audit']['objects'][role]['functions'][phase]for role in ['parent','candidate'])
 assert a['full_metadata']['.args']==b['full_metadata']['.args']
 assert a['instructions']['v_wmma_f32_16x16x16_f16']==b['instructions']['v_wmma_f32_16x16x16_f16']==14
 assert a['instructions']['s_barrier']==b['instructions']['s_barrier']==7
 assert a['full_metadata']['.private_segment_fixed_size']==b['full_metadata']['.private_segment_fixed_size']==0
 changes[phase]=dict(parent_packets=a['instruction_packets'],candidate_packets=b['instruction_packets'],
  parent_bytes=a['byte_size'],candidate_bytes=b['byte_size'],VGPR_unchanged=a['full_metadata']['.vgpr_count']==b['full_metadata']['.vgpr_count'])
result=dict(passed=True,CPU_only=True,GPU_used=False,actual_CTests=3,local_source_and_sanitizer_tests_passed=True,
 artifact_hashes_verified=len(strong['artifact_hashes']),original_failed_gate_preserved=True,
 independent_compiled_audit_passed=True,complete_parent_image_exact=True,
 compiled_specialization=changes,actual_GPU_numerics=False,operator_performance_assessed=False,
 model_performance_assessed=False,normal_selected='R718',normal_default_changed=False,
 source_sha256=sha(Path(__file__)),future_grant=False)
(H/'final-delivery-checks.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
