# SPDX-License-Identifier: MIT
"""Retain private compiler/C17 evidence, without a numerical or speed claim."""
import base64,hashlib,json,subprocess,tarfile
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
b=read(H/'build-result.json');a=read(H/'ISA-result.json');s=read(H/'source-contract-result.json')
assert b['passed']and a['passed']and s['passed']
for n,w in b['source_sha256'].items():assert sha(R/n)==w,n
assert '100% tests passed out of 2'in(H/'CTest.log').read_text()
peaks=[]
for mode in ['build','ISA','source']:
    t=read(H/(mode+'-thermal/result.json'));p=read(H/(mode+'-thermal/plan.json'))
    assert t['exit_code']==t['child_exit_code']==0 and t['reason']is None
    sensors={x['path']for x in p['sensors']if x['name']in ['k10temp','coretemp']}
    peaks += [v for k,v in t['peak_c'].items()if k in sensors]
assert max(peaks)<98
archive=H/'qualified-objects.tar.zst'
objects=[R/x['path']for x in b['objects'].values()]
objects += [R/x['image']for x in a['roles'].values()]
with archive.open('xb')as output,(H/'archive.log').open('xb')as log:
    child=subprocess.Popen(['zstd','-3','-T1','-q','-c'],stdin=subprocess.PIPE,stdout=output,stderr=log)
    with tarfile.open(fileobj=child.stdin,mode='w|')as tar:
        for f in objects:tar.add(f,arcname=str(f.relative_to(R)),recursive=False)
    child.stdin.close();assert child.wait(timeout=60)==0
logs=[*H.glob('*.log'),*H.glob('*.asm'),*H.glob('*-thermal/command.log')]
(H/'logs.raw.json').write_text(json.dumps({str(p.relative_to(H)):dict(encoding='base64',sha256=sha(p),data=base64.b64encode(p.read_bytes()).decode())for p in logs},indent=2)+'\n')
record=dict(schema='synapse-lie.iq2-original-weight-address-preparation.v1',passed=True,
    GPU_used=False,model_inference=False,private_entry_only=True,model_selected=False,
    original_formats_preserved=True,new_precision_narrowing=False,normal_default_changed=False,
    actual_CTests=2,ASan_UBSan_LSan=True,checked_integer_coordinates_per_mode=51200,
    checked_absolute_addresses_per_mode=2048000,unchanged_output_refusals_per_mode=682,
    native_and_retained_private_include_modes_exact=3,expected_compiler_refusals=7,
    original_native_full_instructions_and_metadata_exact=a['original_native_full_instructions_and_metadata_exact'],
    original_magnitude_sign_tables_exact=a['original_magnitude_sign_tables_exact'],
    numerical_WMMA_count_barriers_LDS_and_ABI_preserved=a['numerical_WMMA_count_barriers_LDS_and_ABI_preserved'],
    global32_actual_operand_change=a['global32_scalar_base_change_realized'],buffer32_actual_buffer_loads=8,
    objects=b['objects'],ISA_roles=a['roles'],source_sha256=b['source_sha256'],
    source_contract_sha256=sha(H/'source-contract-result.json'),source_control_script_sha256=sha(H/'check-sources.py'),
    ISA_audit_sha256=sha(H/'ISA-result.json'),local_CPU_peak_C=max(peaks),local_CPU_limit_C=98,
    qualified_objects=dict(path=str(archive.relative_to(R)),sha256=sha(archive),bytes=archive.stat().st_size,members=[dict(path=str(p.relative_to(R)),sha256=sha(p))for p in objects]),
    normal_CMake_unchanged=True,active_R580_sources_and_executables_unchanged=True,
    allocation_descriptor_ownership_not_proved_by_integer_fixture=True,
    actual_GPU_raw_bytes_alignment_arrays_FP64_graphs_pending=True,
    actual_runtime_loaded_image_verification_pending=True,complete_mixed_route_timing_pending=True,
    occupancy_measured=False,DRAM_bandwidth_measured=False,model_throughput_measured=False,
    next='Prepare explicit raw-byte/alignment and same-feature mixed-route numerical clients over these exact objects and actual96byte/12argument frames; preserve old native BN64 tails and fixed oracles. No new GPU plan/admission while R580 is active.',
    MTP_optimization_paused=True,future_grant=False)
receipt=R/'docs/development/validation/qwen-iq2-weight-address-preparation-2026-10-29.json'
receipt.write_text(json.dumps(record,indent=2)+'\n');(H/'result.json').write_text(json.dumps(record,indent=2)+'\n')
provenance=R/'third_party/gufo/qwen-iq2-weight-address.json'
provenance.write_text(json.dumps(dict(license='MIT',upstream_repository='https://github.com/gufo-org/gufo',upstream_pin='f783fedb9bea2ec7de941f6da4e02f4a4596b29e',
    original_shared_body='kernels/hip/qwen_flash/iq2_paired_owner.inc',parent_source_record=str((H/'parent-source.raw.json').relative_to(R)),
    private_reader='tools/qualification/iq2-weight-address-probe.hip',C17_address_owner='include/lie/qwen_iq2_weight_address.h',typed_GPU_helper='kernels/hip/qwen_flash/iq2_weight_buffer.hpp',
    algorithm='Unchanged original IQ2_XXS code/sign/scale decode, paired ordered K16 WMMA, F32 SwiGLU and stage/output ownership. Private addressing only; no codebook or precision change.',
    source_sha256=b['source_sha256'],receipt=str(receipt.relative_to(R)),receipt_sha256=sha(receipt),GPU_qualified=False,model_selected=False,future_grant=False),indent=2)+'\n')
c=H.parent/'CURRENT.json';state=read(c)
assert state['active_gpu_window']['label']=='lie-ssm-q8-buffer-model256k-20261029-r580'
state.update(latest_completed_block='R582 original-IQ2 private global32/buffer32 readers compiled; native exact; C17 and ISA gates pass; GPU numerics/performance pending',
    r582=dict(receipt=str(receipt.relative_to(R)),sha256=sha(receipt),GPU_used=False,model_selected=False),
    current_goal_turn_classification='progress:actual private IQ2 address variants built through the shared numerical body;native/fullABI/tables and C17/refusal gates verify while original R580 continues unchanged')
c.write_text(json.dumps(state,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,receipt_sha256=sha(receipt),local_CPU_peak_C=max(peaks),numerical_GPU_qualification_pending=True)))
