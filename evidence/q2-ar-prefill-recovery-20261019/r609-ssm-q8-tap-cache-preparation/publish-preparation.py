# SPDX-License-Identifier: MIT
"""Publish the executed CPU/static coefficient-reuse preparation only."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
a=read(H/'ISA-audit.json');b=read(H/'build-result.json');g=read(H/'guard-tests.json')
assert a['passed']and b['passed']and g['passed']
assert [x['actual_exit_code']for x in b['commands']]==[0,0,8,0,0]
assert b['CPU_fixture_alias_failure_retained']and not b['numerical_object_recompiled']
for x in(a['object'],a['candidate_image'],a['parent_image']):assert sha(R/x['path'])==x['sha256']
for p,w in a['source_sha256'].items():assert sha(R/p)==w,p
old=a['resources']['parent'];new=a['resources']['candidate']
assert old['metadata']['.vgpr_count']==new['metadata']['.vgpr_count']==211
assert old['reserved_VGPR']==new['reserved_VGPR']==248
assert old['metadata']['.group_segment_fixed_size']==new['metadata']['.group_segment_fixed_size']==49152
assert old['ISA']['instructions']['global_load_b128']==136 and new['ISA']['instructions']['global_load_b128']==9
peaks=[]
for role in('build','CPU-corrected','audit','guards'):
    t=read(H/(role+'-thermal')/'result.json')
    assert t['exit_code']==t['child_exit_code']==(8 if role=='build'else 0)and t['reason']is None
    sensors=read(H/(role+'-thermal')/'plan.json')['sensors'];cpu=[x['path']for x in sensors if x['name']in('k10temp','coretemp')]
    assert cpu and all(t['peak_c'][p]<98 for p in cpu)
    peaks.extend(t['peak_c'][p]for p in cpu)
selected=read(R/'docs/development/validation/qwen-ssm-q8-tile128-preparation-2026-10-30.json')['selected_builds']
for x in selected.values():assert sha(R/x['path'])==x['sha256']
budget=dict(original_Q8_weight_bytes=16384*80*34,original_F16_input_bytes=2048*2560*2,
    original_F32_coefficients_bytes=10240*4*4,coefficient_cache_bytes_per_block=4096,
    extra_LDS_allocation_bytes=0,weight_instruction_payload_both=16384*80*34*16,
    activation_instruction_payload_both=2048*2560*2*64,
    parent_coefficients_lane_payload_upper_bound=640*256*16*128,
    parent_coefficients_lane_payload_masked=10240*(2048//32)*29*4*4,
    candidate_coefficients_lane_payload=40*16*256*16,
    candidate_extra_LDS_coefficient_store_bytes=64*16*256*16,
    coefficient_input_mask='Native convolution computes29 of32tokens per slice;the three boundary values use unchanged boundary kernel.',
    physical_DRAM_traffic_measured=False,hardware_occupancy_measured=False)
put(H/'charged-budget.json',budget)
record=dict(schema='lie.qwen.ssm-q8-tap-cache-preparation.v1',passed=True,GPU_used=False,model_inference=False,
    CPU_CTests=4,ASan_UBSan_LSan=True,invalid_HIP_envelopes_refused=4,
    actual_entry_checks=a['CPU_tests'][0],coefficient_coordinate_checks=a['CPU_tests'][1],
    initial_CPU_fixture_alias_failure_preserved=True,initial_CTest_exit=8,corrected_CTest_exit=0,
    numerical_object_recompiled=False,object=a['object'],image=a['candidate_image'],parent_image=a['parent_image'],
    exact_native_functions=25,exact_native_metadata=True,full_native_argument_bytes=160,
    resources={role:dict(symbol=v['symbol'],used_VGPR=v['metadata']['.vgpr_count'],reserved_VGPR=v['reserved_VGPR'],
        LDS=v['metadata']['.group_segment_fixed_size'],scratch=v['metadata']['.private_segment_fixed_size'],
        static_packets=v['ISA']['instruction_packets'],global_load_b128=v['ISA']['instructions'].get('global_load_b128',0),
        ds_load_b128=v['ISA']['instructions'].get('ds_load_b128',0),static_WMMA=v['ISA']['instructions'].get('v_wmma_f32_16x16x16_f16',0),
        static_CTA_barriers=v['ISA']['instructions']['s_barrier'])for role,v in a['resources'].items()if role in('parent','candidate')},
    charged_instruction_budget=budget,original_numerics_and_store_ownership_preserved=True,new_precision_narrowing=False,
    CPU_peak_C=max(peaks),CPU_limit_C=98,GPU_visibility_masked=True,
    numerical_GPU_qualified=False,operator_performance_assessed=False,model_performance_assessed=False,
    normal_default_changed=False,model_caller_integrated=False,selected='R584',selected_builds=selected,MTP_paused=True,
    source_sha256=a['source_sha256'],ISA_audit_sha256=sha(H/'ISA-audit.json'),guard_tests_sha256=sha(H/'guard-tests.json'),
    previous_goal_turn_classification='progress:R608actual GPU arrays/FP64/graphs/timing,32hash/exact CPU replay/strong/release/two scans committed02ce1b297',
    current_goal_turn_classification='progress:implement current-buffer coefficient reuse in existing LDS;actual CPU/sanitizer/negative HIP tests;full native ELF preservation;global-load packets136to9 with no resource growth',
    next='Link this immutable R609object to the complete SSM qualifier. Refresh/retain coefficient values as well as activations between graph replays;verify raw coefficients,all arrays/FP64/history/tails,actual full native grids/arguments and loaded whole module. Freeze a fresh bounded GPU operator comparison against R608release before any speed or model claim.',
    goal_complete=False,goal_achieved=False,future_grant=False)
for name in('tools/qualification/ssm-probe-graph.h','tools/qualification/ssm-probe-binding.h','tools/qualification/ssm-q8-address.h','src/models/qwen_f16_projection.c','include/lie/qwen_f16_projection.h'):record['source_sha256'][name]=sha(R/name)
record['compile_commands_sha256']=sha(H/'compile-commands.json');record['compiler_version_sha256']=sha(H/'compiler-version.txt')
path=R/'docs/development/validation/qwen-ssm-q8-tap-cache-preparation-2026-10-30.json';put(path,record);put(H/'result.json',record)
x=read(H.parent/'CURRENT.json');x['r609']=dict(receipt=str(path.relative_to(R)),private_kernel_built=True,
    CPU_CTests=4,invalid_HIP_envelopes_refused=4,original_global_load_b128=136,candidate_global_load_b128=9,
    unchanged_reserved_VGPR=248,unchanged_LDS=49152,GPU_used=False,numerical_GPU_qualified=False,performance_assessed=False,normal_default_changed=False)
for k in('next','next_action','next_available_safe_action'):x[k]=record['next']
x['previous_goal_turn_classification']=record['previous_goal_turn_classification'];x['current_goal_turn_classification']=record['current_goal_turn_classification']
for k in('last_completed_block','latest_completed_block'):x[k]='R609private SSM coefficient-reuse CPU/static preparation;actual GPU gate remains open'
x['goal_complete']=x['goal_achieved']=False;put(H.parent/'CURRENT.json',x)
print(json.dumps(dict(passed=True,GPU_used=False,CPU_CTests=4,invalid_HIP_envelopes_refused=4,
    global_load_b128=[136,9],same_reserved_VGPR=248,same_LDS=49152,CPU_peak_C=max(peaks))))
