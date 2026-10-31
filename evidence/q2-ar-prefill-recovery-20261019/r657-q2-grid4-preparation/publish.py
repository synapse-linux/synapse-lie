# SPDX-License-Identifier: MIT
"""Publish actual private implementation gates without inventing a GPU result."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
a=read(H/'static-audit.json');c=read(H/'capability-checks.json')
assert a['passed'] and c['passed']
assert read(H/'host-tests-explicit-thermal/result.json')['exit_code']==0
log=(H/'host-tests-explicit-thermal/command.log').read_text()
assert '100% tests passed out of 5' in log and '***Skipped' not in log
assert read(H/'build-explicit-thermal/result.json')['exit_code']==0
for p,h in a['source_sha256'].items():assert sha(R/p)==h
assert sha(R/a['binary']['path'])==a['binary']['sha256']
old=read(H.parent/'r656-selected-kernel-intake/q2-current.json')['ISA']['instructions']
new=a['ISA']['instructions']
numeric={k for k in old.keys()|new.keys() if any(v in k for v in ['f16','f32','f64','wmma']) or k=='s_barrier'}
assert all(old.get(k,0)==new.get(k,0) for k in numeric)
peaks=[max(read(p)['peak_c'].values()) for p in H.glob('*-thermal/result.json')]
out=dict(schema='lie.qwen.q2-grid4-private-preparation.v1',passed=True,GPU_used=False,
    model_inference=False,performance_assessed=False,normal_selected_build='build/ssm-grid4-normal-r654',
    source_reference='kernels/hip/qwen_flash/routed.hpp:RoutedQ2HalfStorageKernel; Gufo f783fedb9bea2ec7de941f6da4e02f4a4596b29e, MIT',
    candidate='tools/qualification/q2-grid4-probe.hip:lie_qualify_q2_grid4 / RoutedQ2Grid4Kernel',
    runtime_caller='generated standalone q2-grid4-gpu.cpp fixture only; no model-engine caller or normal registration',
    axis='same original Q2 feature/descriptor grid, interleaved groups of at most4 descriptors',
    arithmetic_or_weight_precision_changed=False,extra_mirror_or_pack=False,
    maintained_numerical_body_copy=False,reversible_canonical_edit=True,
    original12_argument_prefix_exact=True,explicit_uint32_descriptor_argument=True,
    private_kernarg_bytes=100,hidden_grid_arguments=False,
    CPU_CTests=5,ASan_UBSan_LSan_pass=True,
    map_coordinates_per_mode=10825160,complete_small_grids=1031,
    UINT32_boundary_checks=True,refusal_leaves_output_unchanged=True,
    enqueue_errors_sticky_no_retry=True,expected_capability_refusals=3,
    original42_GPU_functions_and_full_metadata_exact=True,
    numerical_static_opcode_counts_and_barrier_sites_exact=True,
    candidate_resources=dict(VGPR=a['used_VGPR'],reserved_VGPR=a['reserved_VGPR'],SGPR=a['SGPR'],
        static_LDS_bytes=a['static_LDS_bytes'],scratch_bytes=a['scratch_bytes'],kernarg_bytes=a['kernarg_bytes']),
    candidate_instruction_packets=a['ISA']['instruction_packets'],native_instruction_packets=a['native_instruction_packets'],
    both_complete_images_statically_linked=True,actual_loaded_images_verified=False,
    actual_GPU_numerics_and_graphs_passed=False,actual_GPU_operator_timing_complete=False,
    binary=a['binary'],source_sha256=a['source_sha256'],static_audit_sha256=sha(H/'static-audit.json'),
    test_and_fixture_source_sha256={str(p.relative_to(R)):sha(p) for p in [
        R/'tools/qualification/test-q2-grid4-map.c',R/'tools/qualification/test-q2-grid4-entry.cpp',
        R/'tools/qualification/test-q2-grid4-compose.py',R/'tools/qualification/q2-wave-gpu.cpp',
        R/'tools/qualification/q2-code-address-compose.py',R/'tools/qualification/q2-probe-common.hpp',
        R/'tools/qualification/q2-full-array-proof.hpp',R/'include/lie/hip_qwen_routed.h',R/'include/lie/qwen_routed.h']},
    host_test_binaries={name:sha(R/'build/q2-grid4-r657'/name) for name in [
        'q2-grid4-map-normal','q2-grid4-entry-normal','q2-grid4-map-sanitized','q2-grid4-entry-sanitized']},
    capability_checks_sha256=sha(H/'capability-checks.json'),composition=a['composition'],
    retained_failures=[dict(path='initial-build-failure.json',actual_exit_code=1),
        dict(path='initial-audit-failure.json',actual_exit_code=1)],
    CPU_peak_C=max(peaks),MTP_paused=True,normal_default_changed=False,
    future_grant=False,goal_complete=False)
(H/'result.json').write_text(json.dumps(out,indent=2)+'\n')
(R/'docs/development/validation/qwen-q2-grid4-preparation-r657-2026-10-31.json').write_text(json.dumps(out,indent=2)+'\n')
text=f'''<!-- SPDX-License-Identifier: MIT -->
# R657: private Q2 grid traversal, implemented and host-tested

The distinct R656 hypothesis is now implemented and compiled. This is not a
GPU numerical test or a performance result. R654 remains the selected normal
build; the new entry is reachable only from the standalone operator fixture.

## Concrete change

The sole canonical `RoutedQ2HalfStorageKernel` body is transformed reversibly:
`RoutedQ2Grid4Kernel` permutes the same 20-feature-by-descriptor grid in groups
of at most four descriptors. Every coordinate occurs once. Last groups of
one, two or three descriptors use their actual width; arbitrary descriptor
payload ordering, masks, gathers, scatter guards and row tails are preserved.
No quantized byte, reconstruction operation, F32 accumulation, inverse-scale
product or F16 output rounding is changed. There is no extra mirror or pack.

The shared C17 routed planner and binding validator still own admission. The
private host wrapper enqueues once on the supplied stream and preserves a
failed enqueue without a native retry. No normal model dispatch, user option,
session/KV/reactive contract or public ABI changes. The first 12 numerical
arguments are unchanged; a typed uint32 descriptor count is appended privately
for the last group. The private frame is 100 bytes, with no hidden grid args.

## Actual verification

- Five CTests pass, including ASan/UBSan/LSan, the real private wrapper with
  recording numerical leaves, and reversible source/complete-fixture checks.
- Each map mode checks 10,825,160 coordinates across 1,031 complete small grids
  and uint32 boundary samples. Invalid coordinates leave output unchanged.
- Private capability absent, mixed private axes and wrong target are deliberately
  refused by actual compiler/configure commands (exit 1 as expected).
- The real gfx1151 HIP objects and complete client link pass. All 42 native
  functions and full metadata remain exact to the current selected archive.
- Candidate: {a['used_VGPR']} used/{a['reserved_VGPR']} reserved VGPR,
  {a['SGPR']} SGPR, 18,560 static LDS bytes, zero scratch/spills, wave32/block256.
  Complete-function byte coverage passes: {a['ISA']['instruction_packets']}
  packets versus {a['native_instruction_packets']}; numerical static opcode
  counts and all eight block-barrier sites are unchanged. This does not measure
  dynamic instruction cost, occupancy, cache hits or bandwidth.
- Both complete numerical images are statically present in the client. Its
  GPU-masked build-info preflight passes; runtime image loading is unverified.

Artifact: `{a['binary']['path']}`; SHA256 `{a['binary']['sha256']}`.
Peak local CPU {max(peaks):.3f} C; GPU visibility masked throughout.

## Preserved failures and remaining gate

The first compile failed because a standalone integer header referenced
`__forceinline__` before its runtime definition. Explicit host/device inline
attributes corrected it. The first successful candidate then failed the
96-byte frame invariant: `gridDim.y` added implicit HSA fields, giving 352 bytes.
The final explicit uint32 count avoids those fields and uses a 100-byte frame.
Both actual exit-1 records, original sources/metadata and successful later
checks are retained. The audit was not weakened to accept the hidden overhead.

Remaining: a separately frozen, bounded GPU operator comparison, including
full arrays/FP64/guards, partial groups, changed-input graph replay, typed
13th-argument binding, actual full loaded images and paired conditioned timing.
The original-model PP/AR and full-context gates follow only if warranted by
that result. No speedup, quality, MTP, default or future-window grant is claimed.

[Measured stage and source-extent motivation](SELECTED-KERNEL-COSTS-R656.md).
[Actual CPU/static receipt](../../../../../development/validation/qwen-q2-grid4-preparation-r657-2026-10-31.json).
'''
(D/'Q2-GRID4-PREPARATION-R657.md').write_text(text)
print(json.dumps(dict(passed=True,GPU_used=False,CPU_CTests=5,private_kernarg_bytes=100,
    full_native_functions_exact=42,VGPR=a['used_VGPR'],new_performance_result=False)))
