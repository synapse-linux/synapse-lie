# SPDX-License-Identifier: MIT
"""Record actual private implementation, compiled ISA and CPU gates only."""
import base64
import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

H=Path(__file__).resolve().parent
R=H.parents[2]
E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,d):p.write_text(json.dumps(d,indent=2)+'\n')
build,isa,qualifier,order=[read(H/p)for p in('build-receipt.json','isa-receipt.json','qualifier-receipt.json','wave-order-receipt.json')]
assert all(x['passed']and not x['GPU_used']for x in(build,isa,qualifier,order))
for record in(build,isa,qualifier):
    for name,wanted in record['source_sha256'].items():assert sha(R/name)==wanted,name
for filename,count in [('ctest.xml',2),('qualifier-ctest.xml',3)]:
    suite=ET.parse(H/filename).getroot()
    assert suite.get('tests')==str(count)and suite.get('failures')=='0'
    cases=suite.findall('testcase');assert len(cases)==count
    assert all(c.get('status')=='run'and all(c.find(k)is None for k in('failure','error','skipped'))for c in cases)
full=R/'build/attention-wave-staging-qualifier-r638/Testing/Temporary/LastTest.log'
shutil.copyfile(full,H/'qualifier-full-ctest.log')
events=[json.loads(line)for line in full.read_text().splitlines()if line.startswith('{')]
assert [x['negative_controls']for x in events if 'negative_controls'in x]==[49,49,47]
assert sum(x.get('native_Cpp_FP64_oracle_matches_independent_Python')is True for x in events)==2
thermal={name:read(H/name/'result.json')for name in('build-thermal','audit-thermal','qualifier-thermal',
    'run-review-thermal','legacy-run-review-thermal','wave-order-thermal')}
assert all(x['exit_code']==x['child_exit_code']==0 and x['reason']is None and max(x['peak_c'].values())<98 for x in thermal.values())
review=read(H/'run-review-thermal/command.log')
legacy=read(H/'legacy-run-review-thermal/command.log')
assert review['negative_controls']==45 and legacy['negative_controls']==43
assert review['production_array_gate_cannot_be_bypassed']and legacy['production_array_gate_cannot_be_bypassed']
frozen=R/qualifier['frozen_binary']['path'];assert sha(frozen)==qualifier['frozen_binary']['sha256']
for image in qualifier['expected_images'].values():assert sha(R/image['path'])==image['sha256']
assert len(isa['native_functions_byte_and_metadata_exact'])==7
for path in [H/'candidate-early.isa.txt',H/'candidate-late.isa.txt',H/'candidate-device.ll']:
    body=path.read_bytes()
    save(path.with_suffix(path.suffix+'.raw.json'),dict(encoding='base64',original_file=path.name,
        byte_count=len(body),sha256=hashlib.sha256(body).hexdigest(),data=base64.b64encode(body).decode('ascii')))
sources=dict(build['source_sha256'],**qualifier['source_sha256'])
for name in('tools/qualification/review-attention-query-group-run.py',
            'tools/qualification/test-attention-query-group-run-review.py'):
    sources[name]=sha(R/name)
provenance=dict(**{'SPDX-License-Identifier':'MIT'},source_pin='f783fedb9bea2ec7de941f6da4e02f4a4596b29e',
    parent_provenance='third_party/gufo/qwen-attention-port.json',
    integer_map_provenance='third_party/gufo/qwen-attention-wave-staging.json',
    parent_function='WmmaCausalAttentionKernel<4,16,true,lateV,2048>',
    private_function='WmmaWaveOwnedKAttentionKernel<4,16,true,lateV,2048>',
    shared_file='kernels/hip/qwen_flash/attention_wmma.hpp',
    private_entry='tools/qualification/attention-wave-staging.hip:lie_diag_attention_wave_staging_submit',
    actual_production_caller='src/models/qwen_attention.c -> lie_hip_qwen_attention_wmma',
    production_caller_selects_private_variant=False,arithmetic_changed=False,precision_changed=False,
    changes=['K packet writer ownership','one loop-entry block barrier replaced with wavefront synchronization'],
    GPU_built=True,GPU_launch_verified=False,GPU_numerics_verified=False,performance_measured=False,
    source_notice='third_party/gufo/LICENSE and third_party/gufo-NOTICE retained',source_sha256=sources)
provenance_path=R/'third_party/gufo/qwen-attention-wave-staging-private-r638.json';save(provenance_path,provenance)
receipt=dict(schema='lie.attention.wave-staging.preparation.v1',passed=True,GPU_used=False,model_inference=False,
    implementation_complete=True,HIP_Cpp20_compiled=True,CPU_C17_plan_CTests=2,
    CPU_C17_checks_per_test=76680365,CPU_fixture_reader_CTests=3,
    numerical_reader_rejections_per_new_mode=49,legacy_numerical_reader_rejections=47,
    run_envelope_rejections=45,legacy_run_envelope_rejections=43,
    full_CTest_output_retained=True,JUnit_success_output_truncated=True,
    complete_native_functions_and_metadata_byte_exact=7,
    binary=qualifier['frozen_binary'],images=qualifier['expected_images'],
    compiled_wavefront_release_barrier_acquire_verified=True,static_block_barrier_sites={'parent':7,'candidate':6},
    static_LDS_bytes=29744,scratch_bytes=0,
    used_VGPR={'early':{'parent':231,'candidate':234},'late':{'parent':223,'candidate':226}},
    exactness_class='exact-to-parent',GPU_numerics_verified=False,actual_candidate_GPU_launch_verified=False,
    performance_assessed=False,normal_default_changed=False,MTP_paused=True,future_grant=False,
    selected_build='build/q2-ssm-lds-layout-normal-r627',thermal_results=thermal,source_sha256=sources,
    provenance_sha256=sha(provenance_path),
    remaining=['fresh bounded GPU scope and live checks','complete numerical/graph/loaded-image GPU fixture',
               'complete operator timing and exact independent CPU replay','eligible original-model PP2048/TG128 corpus-walk'],
    evidence_sha256={str(p.relative_to(R)):sha(p)for p in sorted(H.rglob('*'))
        if p.is_file()and p.suffix in('.json','.jsonl','.xml','.log','.py')
        and not any(part.startswith('publication-')for part in p.relative_to(H).parts)},
    document_sha256=sha(D/'ATTENTION-WAVE-STAGING-PREPARATION-R638.md'))
path=R/'docs/development/validation/qwen-attention-wave-staging-preparation-r638-2026-10-31.json';save(path,receipt)
current_path=E/'CURRENT.json';current=read(current_path)
assert current['active_runtime']is None and current['active_gpu_window']is None
assert current['latest_release']['label']=='lie-q2-code-global32-model256k-20261030-r636'
next_action='Freeze one bounded complete GPU attention wave-staging comparison against the current verified R636 release. Run full exact-to-parent arrays/FP64 witnesses/changed-input graphs/loaded images,then both-order operator timing,collection/exact CPU replay/strong closure and external scans. No new model throughput before that prerequisite;normalR627 selected,MTPpaused.'
for key in('next','next_action','next_CPU_action','next_available_safe_action'):current[key]=next_action
current['current_work']='R638 private HIP staging implementation/compilation/CPU/static gates complete; actual GPU qualification remains next'
current['latest_completed_block']=current['last_completed_block']='R638 private attention staging implemented/compiled; CPU/static verification passed, no actual GPU test yet'
current['r638']=dict(status='IMPLEMENTED_COMPILED_CPU_STATIC_PASSED_GPU_QUALIFICATION_PENDING',
    receipt=str(path.relative_to(R)),receipt_sha256=sha(path),GPU_used=False,normal_default_changed=False,next=next_action)
current['previous_goal_turn_classification']='progress: R637 CPU proof/source and actual-test visibility published in commit1b80c609e'
current['current_goal_turn_classification']='progress: implemented the distinct shared-body HIP candidate,compiled both variants,bound retained parent,completed emitted ISA/wave-order and actual CPU/sanitizer/rejecting-oracle tests'
current['latest_test_visibility']='R638 compiled/private and CPU/static only;R636 latest actual GPU/model test with global32 privateOFF'
current['goal_achieved']=current['goal_complete']=False
save(current_path,current)
print(json.dumps(dict(passed=True,implemented=True,GPU_used=False,CPU_CTests=5,
    full_images=2,native_functions_exact=7,receipt=str(path.relative_to(R)),receipt_sha256=sha(path))))
