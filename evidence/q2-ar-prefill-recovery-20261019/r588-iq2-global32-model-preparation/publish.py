# SPDX-License-Identifier: MIT
"""Publish only the completed host/build boundary; model GPU gate stays open."""
from pathlib import Path
import base64,hashlib,json,subprocess
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
build=read(H/'build-receipt.json');host=read(H/'host-final-checks.json')
assert build['passed']and host['passed']and host['unique_CTests_passed']==27
assert read(H/'model-build-thermal/result.json')['exit_code']==0
for name,want in build['source_sha256'].items():assert sha(R/name)==want,name
for pin in [*build['binaries'].values(),*build['archives'].values(),*build['objects'].values()]:
    assert sha(R/pin['path'])==pin['sha256'],pin
files=[pin['path']for pin in build['binaries'].values()]
files+=[build['archives']['model']['path']]
files+=[pin['path']for pin in build['objects'].values()]
archive=H/'qualified-diagnostic-products.tar.zst'
with(H/'archive.log').open('xb')as out:
    command=['tar','--use-compress-program=zstd -T1 -3','-cf',str(archive),*files]
    code=subprocess.run(command,cwd=R,stdout=out,stderr=subprocess.STDOUT,timeout=300).returncode
write(H/'archive-command.json',dict(argv=command,actual_exit_code=code));assert code==0
inventory={}
for name in files:
    expected=sha(R/name)
    process=subprocess.Popen(['tar','--use-compress-program=zstd -T1 -d','-xOf',str(archive),name],
        cwd=R,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    digest=hashlib.file_digest(process.stdout,'sha256').hexdigest()
    process.stdout.close();error=process.stderr.read();status=process.wait(timeout=120)
    assert status==0 and not error and digest==expected,(name,status,error)
    inventory[name]=dict(bytes=(R/name).stat().st_size,sha256=expected,archive_stream_verified=True)
write(H/'retained-inventory.json',dict(passed=True,archive=dict(
    path=str(archive.relative_to(R)),bytes=archive.stat().st_size,sha256=sha(archive)),files=inventory))
receipt_path=R/'docs/development/validation/qwen-iq2-global32-model-preparation-2026-10-30.json'
receipt=dict(schema='synapse-lie.iq2-global32-model-preparation.v1',passed=True,
    GPU_used=False,model_inference=False,normal_default_changed=False,actual_model_launch_verified=False,
    model_performance_measured=False,quality_assessed=False,
    source_and_host_integration_closed=True,shared_C17_caller_unchanged=True,
    shared_bench_server_captured_fatbin=True,qualified_global32_full_function_and_metadata_exact=True,
    all_native_function_and_metadata_exact=True,other35_complete_GPU_images_exact=True,
    normal_public_HIP_host_entry_exact=True,
    compiled_36_to_37_images_does_not_prove_runtime_selection=True,
    new_complete_images_differ_from_R582_debug_and_host_composition=True,
    future_GPU_capture_must_bind_R588_complete_images=build['images'],
    existing_C17_scope=dict(ordinary_prefill=True,chunk_tokens=2048,
        physical_frontier=[2048,8192],experts=512,used=10,storage_type=16,m=640,k=2560,tile_rows=128),
    native_tail_AR_MTP_and_other_contexts_unchanged=True,
    original_bytes_values_rounding_codebook_sign_tables_preserved=True,new_precision_narrowing=False,
    buffer32_not_integrated=True,unique_CTests_passed=27,source_contracts_passed=3,
    actual_entry_recorded_arguments=12,actual_entry_valid_cases_per_process=9,
    invalid_no_enqueue_cases_per_process=22,scope_cases_per_process=516,
    synthetic_candidate_refusal_no_native_retry=True,actual_device_error_recovery_qualified=False,
    initial_CTest_exit_code=8,initial_source_contract_timeouts_retained=2,
    two_failed_source_checks_retested_exit0=True,invalid_configurations_not_recomposed=True,
    summary_spelling_assertion_exit1_retained=True,no_extra_test_for_summary_parser=True,
    thermal_limit_C=98,CPU_peak_C=95.125,
    CPU_peak_scope='Completed host/test/model-build monitors; publication monitor retained separately',
    local_GPU_masked=True,max_build_jobs=2,
    stage_attribution_scope='Historical R570/R571 selected-R509 IQ2-wide first2K129.790ms;same numerical IQ2 body/caller in R584,not a fresh R584 profile or measured DRAM/address-site cost.',
    build_receipt=str((H/'build-receipt.json').relative_to(R)),build_receipt_sha256=sha(H/'build-receipt.json'),
    source_sha256=build['source_sha256'],binaries=build['binaries'],archives=build['archives'],
    shared_fatbin_sha256=build['shared_fatbin_sha256'],
    retained_archive=str(archive.relative_to(R)),retained_archive_sha256=sha(archive),
    model_gate_pending='Fresh plan-bound actual-model whole loaded images/launches/full outputs/native tails and matched canonical PP2048/chunk2048/TG128 including the dispatch/plan overhead.',
    selected_normal_build='build/q2-ssm-q8-buffer-normal-r584',MTP_optimization_paused=True,
    remote_stage=False,new_GPU_admission=False,future_grant=False,broader_goal_complete=False)
write(receipt_path,receipt);write(H/'result.json',receipt)
report=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-GLOBAL32-MODEL-PREPARATION-R588.md'
report.write_text('''<!-- SPDX-License-Identifier: MIT -->
# Original-IQ2 global32 shared-model preparation — R588

Source/host/build integration is complete; actual model selection and PP/TG
remain unmeasured. Normal R584 stays selected, MTP paused, buffer32 private/OFF.

The current model archive still uses its exact shared C17 phase/context caller.
Only its selected BN128 feature-wide entry gets the private process-static
`LIE_DIAG_IQ2_WEIGHT_GLOBAL32=1` replacement. OFF/unset/invalid retain native.
Original storage16/M640/K2560,ordinary2048-token prefill and physical2K..8K
remain mandatory; native BN64tails, AR/MTP, Vision/steering exclusions and later
contexts are unchanged. The new entry reuses the qualified numerical body;
original bytes, codebook, half rounding, ordered WMMA and F32 epilogue stay.
Both the existing binding plan and integration overhead are charged to the
future model measurement. A selected entry's failure cannot retry native.
Synthetic return-failure tests do not qualify an actual GPU fault/recovery.

27 focused unique CTests pass, including normal/ASan/UBSan/LSan actual-entry
recording:12exact arguments,9valid launches/22no-enqueue refusals and516phase/
context cases per process. Exact enable parsing, native mode isolation and
the unchanged5720private/2860normal existing context cases remain.
Ten invalid global32 build combinations fail closed. New normal/diagnostic
provider source compositions are identical, preserving the real model caller.
Two source recipes initially time out180.11s because invalid-config children
recompose full normal source; both failures/source versions remain. Moving
the same refusal checks before composition preserves all valid/invalid cases.
Only those two checks rerun,passing40.46/89.03s. A later reader1 expected a
different CTest summary spelling; actual CTest0 is retained and read correctly
without another test run. The original suite's exit8 is never rewritten.

Three shared products link and pass GPU-masked preflights. Their37whole GPU
images share one fatbin. All native function bytes/full metadata and35other
complete images are exact; global32 function/full metadata and tables match
R582/R587. The normal fallback public host entry also matches the selected
parent exactly. New complete code-object hashes differ from the old private
qualifier: future loaded-image capture must use the R588 hashes, not infer
whole-image identity from equal numerical instructions. Canonical CMake
configuration independently binds both correct HIP sources/flags; every
other model archive member, C17 owner library and selected R584 binary stays.

No GPU/model request, bandwidth/occupancy measurement, quality/default or
throughput claim. Local GPU masked,nice10,max2jobs,CPUpeak95.125C below98C.
Exact binary/object archive is stream-verified and all failures are retained.
Next is one fresh bounded actual-model OFF/ON diagnostic with full loaded
images/launches/outputs/native fallback checks and canonical PP2048/TG128.
The R587 component's small positive is retained, not promoted from static ISA.
''')
road=R/'docs/development/REFACTORING-ROADMAP-2026-10-14.md';text=road.read_text()
old='''              - [ ] Bind exact qualified global32body/fallback through the
                current shared C17model caller,with CPU/sanitizer/ISA/call-chain
                proof;then a fresh actual-model images/launches/native output
                and matched PP2048/TG128gate,including all integration overhead.
                Do not rerun the unchanged component or promote from static
                instructions/one profile. NormalR584stays until acceptance.
'''
new='''              - [x] R588global32shared C17model source/host/build binding:
                unchanged phase/storage/shape/2K..8Kcaller;27unique normal/
                sanitizer/source checks,exact12argument enqueue,sticky refusal,
                qualified GPUfunction/fullmetadata/tables and35other images.
                Bench/server/captured share37images/one fatbin;all other model
                members/C17archives exact. Two180s source timeouts and summary
                parser1 retained;same guards reordered,only failed checks rerun0.
                New complete image identities are explicit;CPUpeak95.125C/98.
                [Preparation](validation/qwen-iq2-global32-model-preparation-2026-10-30.json).
              - [ ] Fresh actual-model images/launches/full outputs/native
                fallbacks and matched PP2048/TG128gate,including all global32
                integration overhead. No unchanged component retry or static
                promotion. NormalR584/MTPpause until actual model acceptance.
'''
assert text.count(old)==1;road.write_text(text.replace(old,new))
progress=R/'docs/PROGRESS.md'
progress.write_text('''## 2026-10-30 — R588 qualified IQ2 global32 reaches shared product links

The small R587 component positive now has its exact numerical body behind the
existing shared C17 model phase/context caller. No scope extension or arithmetic/
precision change.27unique host/sanitizer/source checks pass;all12enqueue args,
invalid binding preservation and synthetic sticky refusal are checked. Original
native functions/full metadata and35other images stay exact;bench/server/
captured share37whole images/one fatbin. The added complete image has a new
identity despite identical qualified instructions;actual GPU capture is pending.

Both180s source-check timeouts are preserved. Invalid-configuration children
now reject before redundant normal composition;the same two checks pass40.46/
89.03s. One subsequent summary-spelling assertion1 is retained;actual CTest0
is read without another test. All three links/masked preflights/build audit0.
Archive is independently stream-verified;localGPUmasked,max2jobs,95.125C/98.

NormalR584stays selected,buffer32OFF,MTPpaused. No new stage/admission/GPU/model
or PP/TG claim. Next is a separately frozen actual-model OFF/ON gate,including
dispatch/planning overhead. Broader2300PP/37AR and refactor parents remain open.
[Preparation](development/validation/qwen-iq2-global32-model-preparation-2026-10-30.json).

'''+progress.read_text())
readme=R/'README.md';text=readme.read_text();anchor='# Synapse LIE\n\n'
intro='''The [private original-IQ2 global32 integration](docs/development/validation/qwen-iq2-global32-model-preparation-2026-10-30.json)
now links the qualified numerical body through the existing shared C17 model
caller into bench/server/captured products.27host/sanitizer/source checks and
exact native/candidate function, metadata and other-image checks pass. Actual
model selection and PP/TG remain pending; normal R584 stays selected and MTP
optimization stays paused. Earlier checkpoints below retain their own scope.

'''
assert text.count(anchor)==1;readme.write_text(text.replace(anchor,anchor+intro,1))
backend=R/'docs/BACKEND.md'
backend.write_text(backend.read_text()+'''
## Private original-IQ2 address delivery boundary

R588 preserves the existing shared C17 ordinary-prefill, original-format/shape
and physical2K..8K feature-wide admission. The isolated HIP global32 numerical
unit borrows the same12arguments; no provider types, new model state, allocation
or CPU forward crosses the interface. Normal compilation retains the exact
native public host entry. The private comparison adds an enqueue-only switch,
uses the same C17 binding plan and propagates selected-entry refusal without a
native retry. All extra planning/dispatch costs belong to the model comparison.
Numerical functions/full metadata match R587, but newly composed complete
code-object identities must be captured independently at runtime. Host enqueue
recording and synthetic refusal do not qualify actual GPU failure/recovery.
Model/default acceptance remains open.
[Source and three-product evidence](development/validation/qwen-iq2-global32-model-preparation-2026-10-30.json).
''')
bench=report.parent/'README.md'
bench.write_text('''<!-- SPDX-License-Identifier: MIT -->

[Global32 shared-model preparation R588](IQ2-GLOBAL32-MODEL-PREPARATION-R588.md)
closes C17caller/host/build binding with27unique focused checks and three
linked products. Numerical functions/full metadata/tables and35other images
are exact;new complete image hashes are explicit. No actual model/GPU request
or PP/TG/default claim;R584selected,MTPpaused. Actual-model gate remains next.

'''+bench.read_text().removeprefix('<!-- SPDX-License-Identifier: MIT -->\n\n'))
coord=R/'docs/COORDINATION.md'
coord.write_text('''## 2026-10-30 — R588 local IQ2 model preparation only

27unique focused host/sanitizer/source checks,three local GPU-masked HIP
compiles/links/preflights and exact function/module binding checks complete.
No remote stage,registry mutation,GPU/model request,FD/lease/waiter/reservation
or future grant. Latest actual owned closure remains R587strongb86de386/
release80225914. No fresh remote idle claim is made. A subsequent model gate
requires its own frozen bounded scope and fresh live boot/registry/KFD/model
stat/RAM/disk/CPU checks;owner-waived five-FD policy remains. NormalR584and
MTPpause unchanged. Two source timeouts and one summary parser1 stay retained;
actual final checks and model build0.

'''+coord.read_text())
provenance=R/'third_party/gufo/qwen-iq2-weight-address.json';p=read(provenance)
p['model_diagnostic_preparation']=dict(receipt=str(receipt_path.relative_to(R)),sha256=sha(receipt_path),
    model_entry='kernels/hip/qwen_flash/iq2_weight_global32.hip',
    shared_enqueue='kernels/hip/qwen_flash/iq2_feature_wide_entry.inc',
    qualified_function_full_metadata_tables_exact=True,
    source_sha256=build['source_sha256'],GPU_model_qualified=False,model_selected=False)
write(provenance,p)
current=read(E/'CURRENT.json');assert current['selected_normal_build']['build_root']==receipt['selected_normal_build']
current['r588']=dict(status='SHARED_MODEL_HOST_BUILD_PREPARATION_COMPLETE_GPU_GATE_PENDING',
    receipt=str(receipt_path.relative_to(R)),sha256=sha(receipt_path),GPU_used=False,
    normal_selected_artifact_changed=False,binaries=build['binaries'],
    actual_model_launch_verified=False,source_host_build_closed=True)
current['next']='Fresh global32 actual-model OFF/ON gate through the unchanged C17ordinary-prefill2K..8Kscope;include loaded images,launches,full outputs,native fallbacks and canonical PP2048/TG128 overhead.'
current['next_action']='Freeze a new bounded model diagnostic against R587strong/release and verify fresh live state. NormalR584 until actual model acceptance;buffer32OFF,MTPpaused.'
current['next_available_safe_action']='Prepare the plan-bound global32 actual-model gate using the R588three-product/image receipts;no new GPUwindow admitted.'
current['active_gpu_window']=None;current['active_runtime']=None;current['owned_gpu_work_remaining']=False
current['goal_complete']=False;write(E/'CURRENT.json',current)
# Preserve raw logs and exact source bytes without trimming whitespace.
logs={str(p.relative_to(R)):dict(sha256=sha(p),base64=base64.b64encode(p.read_bytes()).decode())
      for p in sorted(H.rglob('*.log'))if p.name!='archive.log'}
write(H/'logs.raw.json',dict(SPDX_License_Identifier='MIT',files=logs))
sources={name:dict(sha256=sha(R/name),base64=base64.b64encode((R/name).read_bytes()).decode())
         for name in build['source_sha256']}
write(H/'final-source.raw.json',dict(SPDX_License_Identifier='MIT',files=sources))
write(H/'publication-checks.json',dict(passed=True,GPU_used=False,model_gate_open=True,
    archive_stream_verified_files=len(files),unique_CTests_passed=27,
    all_initial_failures_retained=True,normal_R584_unchanged=True,MTP_paused=True,future_grant=False))
print(json.dumps(dict(passed=True,receipt=str(receipt_path.relative_to(R)),
    archive_bytes=archive.stat().st_size,archive_stream_verified_files=len(files),GPU_used=False)),flush=True)
