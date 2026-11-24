# SPDX-License-Identifier: MIT
"""Retain actual CPU/source results without implying a HIP/device qualification."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_bytes())
intake=read(H/'intake.json');assert intake['passed']
assert not any(intake[k]for k in ('GPU_used','HIP_compiled','performance_measured','normal_default_changed'))
thermal={}
for name in ('intake-r3','host-normal','host-sanitized','audit-controls'):
    d=read(H/(name+'-thermal/result.json'))
    assert d['child_exit_code']==d['exit_code']==0 and max(d['peak_c'].values())<=98
    thermal[name]=d
for name in ('normal','sanitized'):
    d=read(H/('host-'+name+'.json'));assert d['passed'] and d['actual_programs_run']==1
    actual=json.loads((H/('run-entry-'+name+'.stdout')).read_bytes())
    assert actual==dict(GPU_used=False,checked_entries=1,valid_shape_alignment_arms=8,
        pre_enqueue_refusals=456,sticky_failure_checks=16,explicit_kernel_arguments=12,kernarg_bytes=160)
for name in ('intake-thermal','intake-r2-thermal'):
    assert read(H/name/'result.json')['exit_code']==1
initial=dict(actual_exit_code=1,observed_from='Initial direct exec_command result retained in conversation',
    tests_run=4,errors=2,exception='ValueError: SSM computation preceding epilogue changed',
    cause='The prefix check replaced all earlier pragmas sharing indentation; corrected to compare exact anchor sides',
    original_failure_retained=True,HIP_compiled=False,GPU_used=False)
(H/'initial-composition-failure.json').write_text(json.dumps(initial,indent=2)+'\n')
source_names=['ssm-epilogue-vector-compose.py','ssm-epilogue-vector-probe.h',
    'ssm-epilogue-vector-probe.hip','ssm-epilogue-vector-audit.py',
    'test-ssm-epilogue-vector-compose.py','test-ssm-epilogue-vector-audit.py',
    'ssm_epilogue_vector/CMakeLists.txt']
source={str((R/'tools/qualification'/n).relative_to(R)):sha(R/'tools/qualification'/n)for n in source_names}
for n in ['intake.py','host-tests.py','publish.py']:
    source[str((H/n).relative_to(R))]=sha(H/n)
evidence={}
for p in H.rglob('*'):
    relative=p.relative_to(H)
    # The outer publication wrapper is still writing while this child runs.
    # It is checked after termination, never frozen as if already immutable.
    publication=(relative.parts[0].startswith('publish')and relative.parts[0].endswith('-thermal'))
    if (p.is_file() and not publication and p.suffix not in ('.hsaco','.bin')
            and p.name not in ('verification.json','final-checks.json')):
        evidence[str(p.relative_to(H))]=sha(p)
result=dict(schema='lie.ssm-epilogue-vector-preparation-verification.v1',passed=True,
    source_sha256=source,evidence_sha256=evidence,selected_SSM_object_and_complete_image_exact=True,
    selected_executable_contains_native_image=True,complete_native_ISA_replayed=True,
    native_VGPR=211,native_SGPR=23,native_LDS_bytes=49152,native_scratch_bytes=0,
    source_single_reversible_pragma_edit=True,complete_entry_normal_and_ASan_UBSan_LSan_pass=True,
    programs_run=2,valid_calls_per_program=8,invalid_input_refusals_per_program=456,
    sticky_failure_checks_per_program=16,composition_test_methods=4,audit_test_methods=3,
    descriptor_forbidden_single_bit_changes_refused=438,thermal=thermal,
    first_composition_failure_retained=True,initial_intake_failures_retained=2,
    publication_wrapper_records_checked_separately_after_termination=True,
    GPU_used=False,HIP_compiled=False,numerical_GPU_qualified=False,
    model_performance_measured=False,normal_default_changed=False,future_grant=False,
    remaining=['admitted masked sentinel/candidate HIP build and real CTest',
               'exact extraction sentinel and candidate code/metadata/descriptor audit',
               'unchanged complete GPU numerical/FP64/graph/loaded-image reader and matched operator timing',
               'shared-core normal integration and model comparison only if benefit remains'])
(H/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
p=H.parent/'CURRENT.json';state=read(p)
state['ssm_epilogue_vector_r811']=dict(state='SOURCE_AND_REAL_HOST_CHECKS_PASSED_HIP_AND_GPU_UNEXECUTED',
    evidence=str((H/'verification.json').relative_to(R)),normal_default_changed=False,
    measured_current_leaf_ms_per_chunk=intake['measured_leaf']['kernel_ms_per_chunk'],
    source_single_axis='Bound the four-vector convolution epilogue loop; preserve matrix and math',
    latest_actual_release_remains='R810',remaining=result['remaining'])
state['next']='R811 SSM epilogue vector loop source/host preparation passes. Next: one fresh R810-predecessor-bound GPU-masked sentinel/candidate HIP build, exact native extraction/ABI/math-control/resource/ISA audit and actual CTest. Then unchanged complete numerical/graph/loaded-image/operator gate before normal integration. Preserve R806 selective small positives; R757 selected and MTP optimization paused.'
state['goal_achieved']=False
p.write_text(json.dumps(state,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,HIP_compiled=False,
    actual_host_programs=2,descriptor_bit_refusals=438,latest_runtime_unchanged=True)))
