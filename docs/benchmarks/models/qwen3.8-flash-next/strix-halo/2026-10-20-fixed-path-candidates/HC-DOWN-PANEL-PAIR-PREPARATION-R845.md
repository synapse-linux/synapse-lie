<!-- SPDX-License-Identifier: MIT -->
# HC-down paired-feature implementation: R845

The private paired-feature kernel, actual four-pointer enqueue entry, C17 span/
grid policy, graph verifier and complete-operator qualification recipe are now
implemented. The native model/default path is unchanged. This is CPU-qualified
source preparation, not a compiled HIP kernel or a performance result.

Current follow-up: R843 has strongly closed/released. The original Mini R848
now owns `.157`; R847 never staged/admitted. The R846 source capsule and this
numerical candidate remain unchanged. Actual HIP/device qualification follows
the Mini's full release under a new predecessor-bound scope.

## Measured scope and one implementation axis

The closed R842 control profile reaches HC-down 96 times per PP2048 chunk. Its
kernel sum is 88.349402 ms at 2K and 90.970371 ms at 256K. Those profiled values
are stage attribution, not ordinary model throughput or a physical bandwidth
ceiling. R843 separately measures the already-qualified indexer change; it
continues under its original keeper and frozen inputs.

The new axis is input-tile reuse across two feature panels. Original F16 W/X,
BM64/BN32/BK256, eight wave32s, the padded one-buffer LDS arrays, the two ordered
F32 K16 accumulation chains, scale 0.25, SiLU and both F32/F16 publications stay
in place. Five feature-panel groups become three groups with 2/2/1 panels.
The last group never loads or publishes the nonexistent sixth panel.

The numerical source adapter composes from the exact retained native body and
reverses to it byte-for-byte. Both panel WMMA loops and publication rounding
boundaries are copied from that body. The native source itself is unchanged.
This is the same MIT ggml/GSQHalo algorithm and pin retained by
`hc_down_f16.hip`; it is a different B-residency mechanism from R497's larger
160x64/BK128 tile, not an unchanged retry of that negative.

| Quantity per complete operator | Native | Candidate source schedule |
| --- | ---: | ---: |
| Grid | 5x64 | 3x64 |
| Valid native output tiles | 320 | 320 |
| Output coordinates | 655,360 | 655,360 |
| Logical weight requests, bytes | 419,430,400 | 419,430,400 |
| Logical input requests, bytes | 209,715,200 | 125,829,120 |
| Source-declared LDS bytes | 50,688 | 50,688 |
| Barriers per full-group CTA | 81 | 161 |
| Barriers in the final one-panel CTA | 81 | 81 |

Logical requests fall by 83,886,080 bytes, or 13.3333% of the original logical
reads. That is not observed DRAM traffic or a predicted speedup. Extra live
accumulators/load vectors, the additional barriers, longer CTAs and fewer
independent groups can negate it. Actual compiler allocation, spills, complete
GPU outputs and timing remain required. There is no extra weight mirror,
requantization, original F32 narrowing, model payload read or cache change.

## Executed local controls

The final 19 actual commands pass under GPU masking and the local 98 C thermal
guard; peak 91.625 C. GCC compiles the C owner as C17, and G++ compiles the
enqueue recorder as C++20. Four host binaries execute in normal and
ASan/UBSan/LSan modes. CMake/CTest and HIP compilation are not available locally
and are not claimed as executed.

- Exact coordinate enumeration covers all 320 tiles and 655,360 outputs once.
  The 2/2/1 tail and each panel's even/odd K16 sequence are checked separately.
- C17 graph/plan controls reject 59 faults per mode; the actual private enqueue
  recorder rejects 164 invalid requests per mode before any enqueue/error query.
  Both default/private streams and a launch error without retry are exercised.
- The numerical/protocol composers reject 24 changed/ambiguous/already-composed
  sources. Six array/FP64/graph/log oracle functions retain identical ASTs.
- The actual inner reader consumes all 120 synthetic full-array pairs and 216
  FP64 samples, rejects 36 deliberate F32/F16 defects and 105 graph/protocol
  faults, including the obsolete native grid in the paired arm. These are CPU
  checker fixtures, not GPU numerical parity or original-weight inference.

The earlier 17-command host pass remains retained separately. Adding the real
reader controls required the final extended batch; it does not replace an
earlier failed run. No GPU candidate has been built, selected or measured.

## Integration and remaining gates

The qualifier's real caller is `lie_qualify_hc_down_panel_pair`: the unchanged
C17 fixed-surface span validator must accept the binding before either HIP
entry is enqueued. The native control calls `HcDownFixedSurfaceKernel`; the
candidate calls `HcDownPanelPairKernel`. Both have four borrowed pointers.
Function identity is checked before graph arguments, and the actual 5x64/3x64
grid is checked before reusing the original four-pointer argument reader.

The existing full operator fixture is reused with one reversible graph-protocol
include change. Its original arrays, FP64 witnesses, three changed-input graph
replays, three timing banks, idle conditioning, event boundaries and all 14
alternating pairs remain unchanged. Two declared warmup pairs remain excluded
from timing decisions; slow samples are retained. The reader schema changes
only to identify this concrete variant. Actual audited object hashes/symbols
are required when linking the qualifier; none are guessed here.

- [x] Implement private numerical composition and borrowed launch entry.
- [x] Verify C17 geometry, full output-coordinate coverage and enqueue refusal.
- [x] Run normal and ASan/UBSan/LSan host binaries.
- [x] Exercise complete CPU reader and negative controls.
- [x] Prepare isolated HIP object and imported-object client CMake recipes.
- [ ] After current Mini R848 release, freeze a new predecessor-bound masked
      build scope; R847's never-staged plan is stale.
- [ ] Compile actual HIP; audit complete native/candidate functions, ABI,
      target, LDS/VGPR/scratch/spills and native control neutrality.
- [ ] Link the full operator qualifier with actual audited objects/symbols;
      run its declared CTests.
- [ ] Qualify full GPU arrays/FP64 witnesses, guards, changed-input graphs,
      complete loaded images and operator timing.
- [ ] If the concrete operator wins with accepted correctness/resources,
      integrate through the shared core model caller and measure canonical
      PP2048/TG128 separately from profiling. Preserve native fallbacks.

R757 remains selected. MTP optimization stays paused. R843 is not restarted or
changed; no new remote stage, GPU scope, dependency install, host tuning,
cleanup, model-quality claim or future grant follows from this CPU milestone.

Sources: `kernels/hip/qwen_flash/hc_down_panel_pair.hpp` and
`tools/qualification/*hc-down-panel-pair*`, plus the two isolated CMake recipes.
Evidence: `evidence/q2-ar-prefill-recovery-20261019/r845-hc-down-panel-pair-preparation/`.
