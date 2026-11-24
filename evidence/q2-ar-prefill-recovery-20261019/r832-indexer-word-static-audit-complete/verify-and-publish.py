# SPDX-License-Identifier: MIT
"""Record actual build substeps and separate corrected offline static evidence."""
import copy
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
P = H.parent/'r830-indexer-word-build'
D = R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda p:json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f, 'sha256').hexdigest()


j = read(H/'analysis.json')
thermal = read(H/'preparation-thermal/result.json')
assert j['passed'] and thermal['exit_code'] == thermal['child_exit_code'] == 0
assert max(thermal['peak_c'].values()) < 98 and thermal['reason'] is None
assert all(sha(R/name) == pin for name, pin in j['source_sha256'].items())
plan = read(P/'masked-build-plan.json');root = P/plan['label']
verified = read(P/'verification.json');external = read(P/'external-check.json')
strong = read(root/'strong-closure.json');release = read(root/'release.json')
assert verified['passed'] is False and verified['external_passed'] is True
assert external['passed'] and read(P/'external-check-exit.json')['actual_exit_code'] == 0
assert sha(root/'strong-closure.json') == release['strong_closure_sha256'] == verified['strong_sha256']
assert sha(root/'release.json') == external['release_sha256'] == verified['release_sha256']
assert len(strong['artifact_hashes']) == verified['artifact_hashes_verified'] == 109
assert len(external['scans']) == 2 and all(
    not r['owned_pids'] and not r['kfd'] and not any(r['groups'].values()) for r in external['scans'])
resources = {}
for role, row in j['static_audit']['roles'].items():
    f = row['full_metadata']['fields'];isa = row['ISA']
    resources[role] = dict(image_sha256=row['image_sha256'], function_sha256=isa['code_sha256'],
        bytes=isa['byte_size'], instruction_packets=isa['instruction_packets'],
        VGPR=f['.vgpr_count'], SGPR=f['.sgpr_count'], LDS=f['.group_segment_fixed_size'],
        scratch=f['.private_segment_fixed_size'], instruction_prefetch_blocks_128B=row['instruction_prefetch_blocks_128B'])
assert resources['native']['function_sha256'] == resources['sentinel']['function_sha256']
assert all(r['VGPR'] == 45 and r['SGPR'] == 32 and r['LDS'] == 17456 and r['scratch'] == 0 for r in resources.values())
out = dict(passed=True, original_R830_actual_exit_code=1, original_R831_actual_exit_code=1,
    corrected_offline_static_audit_passed=True, actual_HIP_compilations=2,
    actual_CTests=7, original_successful_build_substeps_reused=True,
    artifact_hashes_verified=109, external_retirement_passed=True,
    strong_sha256=verified['strong_sha256'], release_sha256=verified['release_sha256'],
    released_at=release['released_at'], resources=resources,
    GPU_used=False, numerical_GPU_qualified=False, performance_measured=False,
    normal_selected='R757', normal_artifact_promoted=False, future_grant=False)
(H/'final-checks.json').write_text(json.dumps(out, indent=2)+'\n')
report = f'''<!-- SPDX-License-Identifier: MIT -->
# Actual private indexer word build and corrected static audit: R830–R832

R830 actually compiles two private HIP objects with Clang22 and passes all seven
focused CTests,including real C17 normal/sanitizer and source-bound host entries.
The final static stage exits1 because GNU objcopy cannot identify a standalone
EM_AMDGPU control image. The remote independent review is not run after this
failure. Original build/driver/collector exit1 and all109hashes remain recorded;
two independent external scans confirm complete retirement. Nothing is rerun
on the GPU host to repair this tool failure.

The extractor now recognizes a complete little-endian64-bit AMDGPU ELF header
before host-section extraction. It retains the same bounded section/span checks;
host-object fatbin extraction is unchanged. Actual retained native/candidate
images verify both routes;truncation controls fail. R831 reaches the subsequent
descriptor check and exits1 because its candidate policy rejects a changed
instruction-prefetch allocation. That second original failure is also retained.

## Corrected independent offline gate

AMDHSA gfx11 RSRC3 bits9:4 describe instruction-prefetch size in128-byte units.
They are not floating-point controls. The candidate policy permits only this
allocation plus the existing register allocation and independently validated
entry relocation. The unmodified sentinel still requires exact descriptor
controls. All other candidate descriptor bits,full explicit/implicit argument
metadata,LDS,wave32/WGP mode,denormal/rounding/IEEE controls,scratch and spills
remain checked. See the [LLVM kernel-descriptor specification](https://llvm.org/docs/AMDGPUUsage.html#kernel-descriptor)
and [field definition](https://llvm.org/doxygen/AMDHSAKernelDescriptor_8h_source.html).
No compiler or source arithmetic is changed by this reader correction.

R832 reuses the exact compiled objects and replays all11actual compile records
and the real seven-case JUnit result,using one read-only logical-path mapping.
It rechecks all109frozen artifacts before/after the independent actual image,
complete function,ABI/resource and descriptor audit. Three updated method tests
refuse all80metadata mutations and448/432protected sentinel/candidate descriptor
bit changes. No missing/skipped test is counted as passed. Offline audit0,
peak{max(thermal['peak_c'].values())}C under98C. Original R830/R831 failures are
not replaced by the corrected CPU result.

| Role | Function bytes | Static packets | VGPR | SGPR | LDS bytes | Scratch | Instruction prefetch units |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
'''
for role, row in resources.items():
    report += f"| {role} | {row['bytes']} | {row['instruction_packets']} | {row['VGPR']} | {row['SGPR']} | {row['LDS']} | {row['scratch']} | {row['instruction_prefetch_blocks_128B']} |\n"
report += f'''
The sentinel's full6328machine-code bytes equal the native. The candidate is
6584bytes,with1325rather than1270static packets;global atomic-OR sites fall2to0
and all13static block barriers remain. These are static counts,not dynamic
execution,occupancy,bandwidth or speed. The native control is never recompiled;
the sentinel is never linked into a GPU fixture or model.

## Remaining checklist

- [x] Actual masked HIP objects and seven focused CTests.
- [x] Exact native extraction sentinel and complete resource/ABI/numerical-mode audit.
- [x] Original failures,all109hashes and independent external retirement retained.
- [ ] Reuse the qualified four-query F32 scorer with native versus new mark only.
- [ ] Link a complete-array GPU qualifier;prove shared scorer and distinct mark graph nodes.
- [ ] Full score/mask/rank/tie/causal/tail arrays,changed-input graphs and loaded images.
- [ ] Balanced full score-plus-mark timings at short and long context regimes.
- [ ] Positive eligible phase/context model gate and normal delivery if supported.

No GPU numerical run,model inference or new PP/AR improvement exists for this
indexer candidate. R757 remains selected,MTP optimization paused. The latest
actual .157 release is failed R830,not CPU-only R831/R832:strong
`{out['strong_sha256']}`,release`{out['release_sha256']}`at`{out['released_at']}`.
Its workload verdict stays failed while external retirement is passed. A new
window must pin these exact receipts;no owned job or future grant remains.

Evidence:`evidence/q2-ar-prefill-recovery-20261019/r830-indexer-word-build/`,
`r831-indexer-word-offline-audit/`and`r832-indexer-word-static-audit-complete/`.
Raw objects,complete images,metadata and ISA remain in local evidence. Git keeps
source recipes,actual command/thermal records,hashes and compact audit results.
'''
(D/'INDEXER-WORD-ACTUAL-BUILD-R832.md').write_text(report)
current_path = H.parent/'CURRENT.json'
current = read(current_path)
closed = dict(label=plan['label'], state='CLOSED_STATIC_READER_FAILURE_RETIRED_OFFLINE_STATIC_GATE_PASSED',
    plan_sha256=sha(P/'masked-build-plan.json'), strong_sha256=out['strong_sha256'],
    release_sha256=out['release_sha256'], released_at=out['released_at'],
    original_actual_exit_code=1, original_workload_passed=False,
    external_retirement_passed=True, artifact_hashes_verified=109,
    actual_HIP_compilations=2, actual_CTests=7, corrected_offline_static_audit_passed=True,
    numerical_GPU_qualified=False, model_inference=False, performance_measured=False,
    keeper=None, server=None, active_commands=[], owned_GPU_work_remaining=False,
    normal_artifact_promoted=False, normal_selected='R757', future_grant=False,
    evidence=str((H/'final-checks.json').relative_to(R)))
for key in ['latest_release','latest_remote_window','latest_window','active_runtime','active_gpu_window','runtime','active_window']:
    assert current[key]['label'] in (plan['predecessor']['label'], plan['label']), key
    current[key] = copy.deepcopy(closed)
current['indexer_word_actual_build_r830_r832'] = copy.deepcopy(closed)
current['pending_indexer_word_GPU'] = dict(state='COMPILED_AND_STATIC_QUALIFIED_FULL_ARRAY_GRAPH_OPERATOR_GATE_PENDING',
    objects_reused_from='R830', exact_native_sentinel=True, actual_CTests=7,
    numerical_GPU_qualified=False, performance_assessed=False,
    normal_artifact_promoted=False, future_grant=False)
current['next_action'] = ('Reuse the actual R830 candidate object and qualified selected four-query scorer/native mark;'
    'prepare a C17-bound full-array GPU qualifier with shared scorer and distinct mark graph identity. '
    'Freeze only its new link/device scope against actual R830 failed-but-externally-retired release. '
    'No numerical object rebuild or unchanged R822 model retry. R757 selected;MTP optimization paused.')
current_path.write_text(json.dumps(current, indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k != 'resources'}))
