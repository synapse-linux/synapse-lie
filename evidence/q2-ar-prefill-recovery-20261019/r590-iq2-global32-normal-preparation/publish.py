# SPDX-License-Identifier: MIT
"""Retain source/build preparation without claiming automatic GPU acceptance."""
import base64,hashlib,json,subprocess,tarfile
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
b=read(H/'build-receipt.json');host=read(H/'host-final-checks.json')
assert b['passed']and host['passed']and host['unique_CTests_passed']==38
assert read(H/'host-thermal/result.json')['exit_code']==0
assert read(H/'build-thermal/result.json')['exit_code']==1
assert read(H/'resume-build-thermal/result.json')['exit_code']==0
for name,want in b['source_sha256'].items():assert sha(R/name)==want,name
for pin in [*b['binaries'].values(),*b['archives'].values(),*b['objects'].values(),*b['images'].values()]:
 assert sha(R/pin['path'])==pin['sha256'],pin
old=read(H/'parent-sources.raw.json')['files'];name='kernels/hip/qwen_flash/iq2_paired_owner.inc'
assert base64.b64decode(old[name]['base64']).split(b'  constexpr int BK=2',1)[1]==(R/name).read_bytes().split(b'  constexpr int BK=2',1)[1]
parent=read(E/'r588-iq2-global32-model-preparation/build-receipt.json')
for name in ['kernels/hip/qwen_flash/iq2_feature_wide.hip','src/models/qwen_iq2_commit.c',
 'cmake/provider/Source.cmake','cmake/provider/Build.cmake','adapters/gufo-state/qwen-iq2-feature-wide-candidate-edits.json']:
 assert sha(R/name)==parent['source_sha256'][name],name
files=[*b['binaries'].values(),*b['archives'].values(),b['objects']['normal'],b['objects']['global32']]
archive=H/'qualified-normal-products.tar.zst'
subprocess.run(['tar','--zstd','-cf',str(archive),*[x['path']for x in files]],cwd=R,check=True)
entries={x['path']:dict(sha256=x['sha256'],bytes=(R/x['path']).stat().st_size)for x in files}
assert len(entries)==8
child=subprocess.Popen(['zstd','-dc',str(archive)],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
with tarfile.open(fileobj=child.stdout,mode='r|')as tar:
 seen=set()
 for member in tar:
  assert member.isfile()and member.name in entries and member.name not in seen
  seen.add(member.name);f=tar.extractfile(member);d=hashlib.file_digest(f,'sha256').hexdigest()
  assert d==entries[member.name]['sha256']and member.size==entries[member.name]['bytes']
  entries[member.name]['archive_stream_verified']=True
assert child.wait(timeout=30)==0 and seen==set(entries)
write(H/'retained-inventory.json',dict(archive=dict(path=str(archive.relative_to(R)),sha256=sha(archive),bytes=archive.stat().st_size),files=entries))
peaks=[read(H/(p+'/result.json'))['peak_c']for p in ['host-thermal','build-thermal','resume-build-thermal']]
CPU_peak=max(v for x in peaks for k,v in x.items()if k.endswith('hwmon6/temp1_input'))
receipt=dict(schema='synapse-lie.iq2-global32-normal-preparation.v1',passed=True,GPU_used=False,
 original_model_inference=False,quality_assessed=False,automatic_normal_source_and_products_prepared=True,
 automatic_normal_GPU_acceptance=False,selected_normal_changed=False,selected_normal_R584_retained=True,
 accepted_model_receipt='docs/development/validation/qwen-iq2-global32-model8k-2026-10-30.json',
 accepted_model_PP_delta_percent=0.07835653219063765,opposed8K_cell_and_profile_evidence_retained=True,
 shared_C17_phase_shape_storage_scope_unchanged=True,physical_frontier=[2048,8192],chunk_tokens=2048,
 exact_numerical_source_suffix_preserved=True,qualified_global32_function_full_metadata_tables_exact=True,
 all_native_function_full_metadata_tables_exact=True,other35_complete_GPU_images_exact=True,
 complete_image_identities_new_not_assumed_equal=True,future_capture_images={k:b['images'][k]for k in ['normal','global32']},
 canonical_full_provider_configurations=6,unsupported_gfx1100_refusal_retained=True,
 supported_gfx1150_normal_global32_disabled=True,private_comparisons_keep_separate_route=True,
 normal_entry_ignores_private_environment=True,normal_fallback_host_entry_exact=True,diagnostic_host_entry_exact=True,
 unique_CTests_passed=38,normal_ASan_UBSan_LSan=True,actual_enqueue_arguments=12,
 valid_entry_cases_per_process=9,invalid_no_enqueue_cases_per_process=22,scope_cases_per_process=516,
 synthetic_sticky_failure_no_native_retry=True,actual_device_error_recovery_qualified=False,
 initial_build_exit_code=1,initial_build_issue='Configuration fixture requested unsupported gfx1100;existing target guard refused before numerical compilation. Resumed only unexecuted work using supported gfx1150. No production change for this correction.',
 final_build_exit_code=0,local_GPU_visibility_masked=True,max_build_jobs=2,local_CPU_limit_C=98,CPU_peak_C=CPU_peak,
 source_sha256=b['source_sha256'],build_receipt=str((H/'build-receipt.json').relative_to(R)),build_receipt_sha256=sha(H/'build-receipt.json'),
 binaries=b['binaries'],archives=b['archives'],shared_fatbin_sha256=b['shared_fatbin_sha256'],
 model_actual_normal_caller_and_image_gate_pending=True,MTP_optimization_paused=True,future_grant=False,broader_goal_complete=False)
p=R/'docs/development/validation/qwen-iq2-global32-normal-preparation-2026-10-30.json';write(p,receipt)
record=dict(receipt=str(p.relative_to(R)),sha256=sha(p),GPU_used=False,normal_source_prepared=True,actual_automatic_caller_gate_pending=True,selected_normal_changed=False)
current=read(E/'CURRENT.json');current.update(r590=record,latest_completed_block='R590 automatic IQ2 global32 source/host/ISA/shared-product preparation complete;actual normal caller/image gate pending',last_completed_block='R590 source/host/product preparation complete',
 current_work='Actual automatic normal IQ2 global32 caller/image qualification is next;R584 remains selected until it passes.',
 next='Freeze and qualify actual normal R590 products against saved R584 using canonical PP2048/TG128 ordinary C1 AR walks and separate late-fallback trace;private overrides OFF in both arms.',
 next_action='Verify automatic global32 early selection,native tails/late/AR and loaded R590 images;retain all signed samples and R589 counterevidence. No new numerical algorithm or MTP optimization.',
 last_goal_turn=dict(classification='progress',closed='R590 automatic source and product preparation',GPU_used=False,goal_complete=False))
write(E/'CURRENT.json',current)
provenance=R/'third_party/gufo/qwen-iq2-weight-address.json';d=read(provenance);d['normal_preparation']=dict(record,qualified_numerical_source_and_function_preserved=True,normal_environment_override=False,model_selected=False);write(provenance,d)
report=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-GLOBAL32-NORMAL-PREPARATION-R590.md'
report.write_text(repr_PLACEHOLDER)
write(H/'result.json',receipt)
source_files={name:dict(sha256=sha(R/name),base64=base64.b64encode((R/name).read_bytes()).decode())for name in b['source_sha256']}
write(H/'final-sources.raw.json',dict(SPDX_License_Identifier='MIT',files=source_files))
logs={str(p.relative_to(H)):dict(sha256=sha(p),base64=base64.b64encode(p.read_bytes()).decode())for p in H.rglob('*.log')}
write(H/'logs.raw.json',dict(SPDX_License_Identifier='MIT',files=logs))
print(json.dumps(dict(passed=True,GPU_used=False,unique_CTests=38,archive_files=8,receipt=record)),flush=True)
