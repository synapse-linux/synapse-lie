# SPDX-License-Identifier: MIT
"""Bind actual CPU/build/static results; leave numerical/performance GPU gates open."""
import hashlib,json,re,shutil,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];B=R/'build/q2-reuse4-r659'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
audit=read(H/'static-audit.json');build=read(H/'corrected-build-receipt.json');refusals=read(H/'refusal-checks.json')
assert audit['passed'] and build['passed'] and refusals['passed']
for role in ['native_object','candidate_object','binary']:
    row=audit[role];assert sha(R/row['path'])==row['sha256'],row['path']
assert audit['binary']==build['binary']
for phase in ['build','final-build','corrected-build','audit','host-tests','corrected-host-tests','refusals']:
    assert read(H/(phase+'-thermal')/'result.json')['exit_code']==0,phase
assert read(H/'final-host-tests-thermal/result.json')['exit_code']==8
log=(B/'Testing/Temporary/LastTest.log').read_text()
assert len(re.findall(r'^Test Passed\.$',log,re.M))==6
assert log.count('reuse4_coordinates=21453200')==2
reader,=[json.loads(x)for x in log.splitlines()if x.startswith('{"passed": true')]
assert reader['new_refusals']==17 and reader['inherited_typed_grid_refusals']==41 and reader['inherited_full_oracle_refusals']==76
(H/'CTest-LastTest.log').write_text(log)
composition=read(B/'q2-reuse4-generated.composition.json')
assert composition['native_without_expert_reuse']and composition['reverse_exact']
assert composition['generated_sha256']==sha(B/'q2-reuse4-generated.hpp')
assert composition['generated_fixture_sha256']==sha(B/'q2-reuse4-gpu.cpp')
(H/'composition.json').write_text(json.dumps(composition,indent=2)+'\n')
prior=read(H.parent/'r658-q2-grid4-component/window-plan.json')
for field in ['source_sha256','analysis_source_sha256']:
    for name,want in prior[field].items():assert sha(R/name)==want,name
sources=['tools/qualification/'+name for name in ['q2-reuse4-map.h','q2-reuse4-probe.h',
    'q2-reuse4-probe.hip','q2-reuse4-compose.py','test-q2-reuse4-map.c','test-q2-reuse4-compose.py',
    'review-q2-reuse4.py','test-q2-reuse4-review.py','audit-q2-private-traversal.py','q2_reuse4/CMakeLists.txt',
    'q2-grid4-map.h','q2-grid4-entry.inc','q2-grid4-compose.py','q2-wave-gpu.cpp',
    'test-q2-grid4-entry.cpp','review-q2-grid4.py','review-q2-code-reuse.py','q2-array-oracle.py',
    'review-attention-mask-union-run.py','capture-loaded-main.cpp','capture-loaded-hip-code.hpp']]
sources+=['kernels/hip/qwen_flash/routed.hpp','kernels/hip/qwen_flash/routed.hip','src/models/qwen_routed.c']
commands=json.loads((B/'compile_commands.json').read_bytes())
(H/'compile-commands.json').write_text(json.dumps(commands,indent=2)+'\n')
assert not any(x['file'].endswith('/routed.hip')for x in commands)
out=dict(schema='lie.qwen.q2-reuse4-preparation.v1',passed=True,
    source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True,cwd=R).strip(),
    source_has_uncommitted_qualification_updates=True,
    GPU_used=False,model_inference=False,performance_assessed=False,numerical_GPU_qualified=False,
    method='kernel-specialization',axis='L7 descriptor-reuse CTA traversal',regime='prefill BN48 chunk2048',
    reference_source='kernels/hip/qwen_flash/routed.hpp:RoutedQ2HalfStorageKernel',
    candidate_source='tools/qualification/q2-reuse4-probe.hip:RoutedQ2Reuse4Kernel',
    runtime_caller='lie_qualify_q2_reuse4 from standalone q2-reuse4 fixture; no normal model caller',
    operator='routed Q2_K down',shape=dict(m=2560,logical_k=640,physical_k=768,BM=128,BN=48,BK=2),
    current_stage=dict(source='R656 closed R655 diagnostic traces',ms_per_chunk=149.88525425,
        share_percent=11.753543,calls_per_chunk=48),
    hypothesis='Transpose only physical groups containing repeated low16 expert IDs; retain native coordinates for groups without weight-panel reuse.',
    falsifier='No measured benefit or unfavorable uniform/no-reuse overhead under matched complete-operator timing; no gain floor or fitted context threshold.',
    original_quantization_and_numerical_order_preserved_by_composition=True,
    new_weight_mirror=False,requantization=False,descriptor_payload_reordered_by_operator=False,
    static_audit=audit,binary=build['binary'],build_info=build['build_info'],
    actual_CTests=6,normal_and_sanitized_coordinates_each=21453200,
    reader_controls=reader,wrong_map_mutants=4,capability_and_target_refusals=3,
    graph_fixture=dict(planned_replays=3,changed_activations=True,changed_descriptor_order=True,
        constant_descriptor_multiset=True,same_borrowed_addresses=True,restore_before_timing=True,
        required_arrays=33,FP64_witnesses=1056,actual_GPU_execution=False),
    source_sha256={n:sha(R/n)for n in sources},composition=composition,
    compiler=subprocess.check_output(['/opt/rocm/llvm/bin/clang++','--version'],text=True).splitlines()[0],
    prior_frozen_R658_sources_unchanged=True,
    initial_failure_retained=dict(CTest_exit=8,reason='unqualified auto-selected Python lacked NumPy',
        receipt_sha256=sha(H/'initial-reader-environment-failure.json'),fixed_by='explicit existing /usr/bin/python3, no installation'),
    achieved_bandwidth_or_occupancy_measured=False,model_PP_TG_measured=False,
    selected_normal_build='build/ssm-grid4-normal-r654',normal_default_changed=False,MTP_paused=True,
    open_gates=['Fresh bounded GPU operator scope and live admission','Complete GPU arrays/FP64/guards and changed-descriptor graph checks',
        'Actual complete loaded images and typed argument frame','Matched complete operator timing with all samples retained',
        'Original-model C1 PP2048/TG128 corpus-walk qualification of a supported benefit','Automatic shared normal delivery'],
    goal_complete=False,future_grant=False)
(H/'result.json').write_text(json.dumps(out,indent=2)+'\n')
dest=R/'docs/development/validation/qwen-q2-reuse4-preparation-r659-2026-10-31.json'
dest.write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,CTest=6,coordinates_per_mode=21453200,
    reader_refusals=[17,41,76],private_GPU_operator_gate='pending',model_PP_TG='unmeasured')))
