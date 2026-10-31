# SPDX-License-Identifier: MIT
"""Verify current-parent preparation without claiming numerical GPU evidence."""
import hashlib,json,os,re,subprocess,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert all(os.environ.get(k)=='-1'for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
b=read(H/'build-result.json');assert b['passed']and b['CPU_only']and not b['GPU_used']
for n,w in b['source_sha256'].items():assert sha(R/n)==w,n
for pin in b['objects'].values():assert sha(R/pin['path'])==pin['sha256']
for role in ['control','candidate','selected_current']:assert sha(R/b[role]['image']['path'])==b[role]['image']['sha256']
current=read(E/'r669-current-fixed-path-route-intake/build-receipt.json')
for pin in current['normal_binaries'].values():assert sha(R/pin['path'])==pin['sha256']
src=R/'kernels/hip/qwen_flash/iq2_paired_owner.inc';old=H/'parent-paired-owner.inc'
for definitions in [[],['-DLIE_IQ2_PRIVATE_NUMERICAL_QUALIFIER=1','-DLIE_IQ2_FEATURE_WAVE_OUTPUT_QUALIFICATION=1'],
    ['-DLIE_IQ2_PRIVATE_NUMERICAL_QUALIFIER=1','-DLIE_IQ2_FEATURE_HALF_STAGE_QUALIFICATION=1'],
    ['-DLIE_IQ2_PRIVATE_NUMERICAL_QUALIFIER=1','-DLIE_IQ2_FEATURE_ADDRESS_QUALIFICATION=1','-DLIE_IQ2_WEIGHT_ADDRESS_MODE=1']]:
    tokens=[re.sub(r'\s+','',subprocess.check_output(['cc','-E','-P','-x','c',*definitions,str(p)],text=True))for p in [src,old]]
    assert tokens[0]==tokens[1]
commands=read(H/'commands.json');assert len(commands)==8
assert all(x['actual_exit_code']==x['expected_exit_code']for x in commands)
assert sum(x['actual_exit_code']==1 for x in commands)==3
details=(R/'build/iq2-feature-header-reuse-r671/cpu/Testing/Temporary/LastTest.log').read_text()
(H/'actual-CTest-detail.log').write_text(details)
records=[json.loads(line)for line in details.splitlines()if line.startswith('{')]
assert len(records)==2
for record in records:
    assert record==dict(passed=True,GPU_used=False,raw_half_patterns=65536,pipeline_compares=10485760,refresh_mutants_rejected=3)
assert details.count('Test Passed.')==2
assert 'iq2-header-reuse-normal'in details and 'iq2-header-reuse-sanitized'in details
for role in ['control','candidate']:
    x=b[role];assert x['metadata']['.vgpr_count']==232 and x['metadata']['.sgpr_count']==36
    assert x['metadata']['.group_segment_fixed_size']==34944 and x['metadata']['.private_segment_fixed_size']==0
assert b['control']['ISA']['instruction_packets']==2367 and b['candidate']['ISA']['instruction_packets']==2374
assert b['control']['ISA']['code_sha256']==b['selected_current']['ISA']['code_sha256']
for role in ['control','candidate']:
    assert b[role]['tables']==b['selected_current']['tables']
    assert b[role]['metadata']['.args']==b['selected_current']['metadata']['.args']
candidate_asm=(H/'candidate.asm').read_text()
assert candidate_asm.count('global_load_d16_b16')==4
# Two loop loads are actually conditional; initial load sites remain necessary.
assert re.search(r's_cbranch_scc1[^\n]*\n\s*global_load_d16_b16',candidate_asm)
assert re.search(r's_cbranch_vccnz[^\n]*\n\s*global_load_d16_b16',candidate_asm)
price=b['source_pricing'];assert price['source_scale_bytes_per_CTA']==dict(control=2*256*40*2,candidate=2*256*10*2)
assert price['saved_scale_source_requests_bytes_first2K']==7023*5*(40960-10240)==1078732800
qualification=read(R/'docs/development/validation/qwen-iq2-feature-header-reuse-preparation-2026-10-31.json')
assert qualification['report_sha256']==sha(R/qualification['report_path'])
assert qualification['build_result_sha256']==sha(H/'build-result.json')
assert qualification['GPU_numerics_pending']and qualification['complete_operator_timing_pending']and qualification['model_PP_TG_pending']
for name in ['build','publication']:
    t=read(H/(name+'-thermal')/'result.json');assert t['exit_code']==t['child_exit_code']==0 and t['reason']is None
provenance=read(R/'third_party/gufo/qwen-iq2-feature-header-reuse.json');assert provenance['SPDX-License-Identifier']=='MIT'
assert not provenance['default_selected']and not provenance['GPU_numerical_qualified']and not provenance['model_caller_connected']
c=read(E/'CURRENT.json');assert c['r671']['GPU_numerical_qualification_pending']and not c['goal_achieved']
assert c['latest_release']['label']=='lie-current-iq2-route-capture-20261031-r670'
assert not c['owned_gpu_work_remaining']and c['runtime']is c['active_runtime']is c['active_gpu_window']is None
result=dict(passed=True,CPU_only=True,GPU_used=False,source_and_actual_object_hashes_verified=True,
    current_native_control_complete_function_and_metadata_exact=True,native_modes_unchanged=True,
    same_resources_and_zero_spills=True,conditional_loop_header_loads_present=True,
    normal_binaries_unchanged=True,publication_matches_actual_tests=True,
    GPU_numerics_pending=True,complete_operator_timing_pending=True,model_PP_TG_pending=True,
    normal_default_changed=False,goal_complete=False,future_grant=False)
(H/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
