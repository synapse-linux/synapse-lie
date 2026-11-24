# SPDX-License-Identifier: MIT
"""Publish actual CPU/static results without treating them as GPU qualification."""
import base64,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def put(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
a=read(H/'ISA-audit.json');g=read(H/'guard-tests.json');b=read(H/'build-result.json')
assert a['passed']and g['passed']and b['passed']
assert sha(R/a['object']['path'])==a['object']['sha256']
assert sha(R/a['candidate_image']['path'])==a['candidate_image']['sha256']
assert sha(R/a['parent_image']['path'])==a['parent_image']['sha256']
assert all(sha(R/p)==value for p,value in a['source_sha256'].items())
assert all(x['actual_exit_code']!=0 and x['correctly_refused']for x in g['real_HIP_instantiation_refusals'])
assert [x['actual_exit_code']for x in b['commands']]==[0,0,0]
peaks=[]
for name in ('build','audit','guards'):
    p=read(H/(name+'-thermal')/'result.json')
    assert p['exit_code']==p['child_exit_code']==0 and p['reason']is None
    sensors=read(H/(name+'-thermal')/'plan.json')['sensors']
    cpu=[row['path']for row in sensors if row['name']in('k10temp','coretemp')]
    assert cpu and all(p['peak_c'][path]<98 for path in cpu)
    peaks.extend(p['peak_c'][path]for path in cpu)
selected={}
for name,want in [('synapse-lie-bench','1d0d4cfff0362e82be99e324d24f76a21f42aa970030bdeb0f07a03fb0cc91fa'),
    ('synapse-lie-server','87def2913dde715582d35ec41b7f9cf7ecc9b89b05eba87c84781202fab41e05')]:
    p=R/'build/q2-ssm-q8-buffer-normal-r584'/name
    assert sha(p)==want,name
    selected[name]=dict(path=str(p.relative_to(R)),sha256=want)
receipt=dict(schema='lie.qwen.ssm-q8-tile128-preparation.v1',passed=True,
    GPU_used=False,model_inference=False,numerical_GPU_qualified=False,
    operator_performance_assessed=False,model_performance_assessed=False,
    actual_local_CPU_CTests=4,ASan_UBSan_LSan=True,
    invalid_HIP_envelopes_refused=4,actual_entry_checks=a['CPU_tests'][0],
    source_and_output_coordinate_checks=a['CPU_tests'][1],
    exact_native_functions=25,exact_native_metadata=True,full_argument_bytes=160,
    object=a['object'],parent_image=a['parent_image'],candidate_image=a['candidate_image'],
    resources={k:dict(symbol=v['symbol'],used_VGPR=v['metadata']['.vgpr_count'],
        descriptor_reserved_VGPR=v['reserved_VGPR'],LDS=v['metadata']['.group_segment_fixed_size'],
        scratch=v['metadata']['.private_segment_fixed_size'],static_packets=v['ISA']['instruction_packets'])for k,v in a['resources'].items()},
    original_weight_payload_changed=False,new_precision_narrowing=False,
    legacy_preprocessor_modes_preserved=7,arithmetic_contract=a['arithmetic_contract'],
    instruction_payload_budget=a['per2048chunk_bytes'],historical_shape_scope=a['historical'],
    CPU_peak_C=max(peaks),local_CPU_limit_C=98,GPU_visibility_masked=True,
    selected_builds=selected,selected='R584',normal_default_changed=False,MTP_paused=True,
    source_sha256=a['source_sha256'],ISA_audit_sha256=sha(H/'ISA-audit.json'),
    build_result_sha256=sha(H/'build-result.json'),guard_tests_sha256=sha(H/'guard-tests.json'),
    previous_goal_turn_classification='no progress:status-only explanation of retained R601/R605/R606 tests;no executed experiment or state change',
    current_goal_turn_classification='progress:implement and compile current-buffer128x128 kernel,actual normal/sanitizer/negative compile tests,full native ELF preservation and used/reserved resource audit',
    next='Link the exact R607object to complete SSM operator qualifier. Bind candidate128feature grid/full160byteABI,all arrays/FP64/history/tail/changed graphs/loaded whole module;alternate full-operator timing with selected buffer parent. Freeze fresh bounded GPU scope against actual R606release before admission. No model/default promotion until measured useful.',
    goal_complete=False,goal_achieved=False,future_grant=False)
path=R/'docs/development/validation/qwen-ssm-q8-tile128-preparation-2026-10-30.json'
put(path,receipt);put(H/'result.json',receipt)
x=read(H.parent/'CURRENT.json');x['r607']=dict(receipt=str(path.relative_to(R)),GPU_used=False,
    private_kernel_built=True,CPU_CTests=4,used_VGPR=132,descriptor_reserved_VGPR=224,LDS=36864,
    numerical_GPU_qualified=False,performance_assessed=False,normal_default_changed=False)
x['previous_goal_turn_classification']=receipt['previous_goal_turn_classification']
x['current_goal_turn_classification']=receipt['current_goal_turn_classification']
for k in ('next','next_action','next_available_safe_action'):x[k]=receipt['next']
for k in ('last_completed_block','latest_completed_block'):x[k]='R607private SSM current-buffer128x128 CPU/static preparation;GPUgate remains open'
x['goal_complete']=x['goal_achieved']=False;put(H.parent/'CURRENT.json',x)
small=[];large=[]
for p in sorted(H.rglob('*')):
    if not p.is_file()or 'retained-inventory'in p.name or p.name.endswith('.raw.json')or 'publication-corrected-thermal'in p.parts:continue
    row=dict(path=str(p.relative_to(R)),bytes=p.stat().st_size,sha256=sha(p))
    if p.suffix in ('.hsaco','.o')or p.stat().st_size>500000:
        row['retention']='local artifact,exact digest retained;not added as a Git blob';large.append(row);continue
    raw=p.read_bytes()
    try:s=raw.decode()
    except UnicodeDecodeError:large.append(row);continue
    if any(line.rstrip(' \t')!=line for line in s.splitlines()):
        q=p.with_name(p.name+'.raw.json')
        put(q,dict(encoding='base64',original_path=row['path'],original_sha256=row['sha256'],data=base64.b64encode(raw).decode()))
        row['raw_wrapper']=str(q.relative_to(R))
    small.append(row)
put(H/'retained-inventory.json',dict(passed=True,small_files=small,large_local_files=large,original_artifacts_trimmed=False,qualification_scope='CPU/static only;GPU outputs and timings pending'))
print(json.dumps(dict(passed=True,GPU_used=False,CPU_CTests=4,wrong_HIP_envelopes_refused=4,
    selected_builds_unchanged=True,CPU_peak_C=max(peaks),small_files=len(small),large_local_files=len(large))))
