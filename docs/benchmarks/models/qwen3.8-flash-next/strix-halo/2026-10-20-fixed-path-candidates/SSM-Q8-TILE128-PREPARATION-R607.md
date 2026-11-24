<!-- SPDX-License-Identifier: MIT -->
# SSM Q8 tile on the selected buffer path — R607 preparation

The private128x128/BK2,WM4/WN2 kernel is implemented and compiled locally for
gfx1151. Four normal/ASan/UBSan/LSan CPU tests pass. This is source, enqueue,
ownership and static-resource qualification only: **no GPU output or timing
test has run for this candidate**. R584 remains selected and MTP stays paused.

## Measured motivation and one change

Actual selected-build R606 profiles put this SSM input projection first among
individual prefill kernels:155.273ms per2048input chunk at2K and158.258ms across
8K,36calls/chunk. Original M16384/K2560 Q8_0 weights, existing F16 reconstruction,
ordered K16 WMMA/F32 accumulation, fused four-tap convolution and history/tails
are retained. The new entry uses the same C17 shape planner and full160byte
argument frame. Only the private candidate changes BM256/WM8/WN1 to BM128/WM4/WN2;
BN128/BK2 and the accepted buffer-mode2 source loads remain in both arms.

The128x128 shape itself is historical: R6 tested it with the old global-load
body and measured a prefill regression through8K. That result remains valid
for its build/protocol. R607 is its adaptation to current accepted buffer loads,
not a first implementation of that geometry or an unchanged historical retry.
R489's128x64 candidate is a further, separate negative. No old result is promoted.

## Full-function static audit

| Body | Used VGPR | Descriptor-reserved VGPR | LDS bytes | Scratch bytes | Static packets |
|---|---:|---:|---:|---:|---:|
| Selected buffer256x128 | 211 | 248 | 49152 | 0 | 3868 |
| Private buffer128x128 | 132 | 224 | 36864 | 0 | 2032 |
| Retained global128x128 | 133 | 224 | 36864 | 0 | 2029 |

The candidate retains32static WMMA packets per block versus64in the parent,
but doubles the block count. That is the same useful matrix work, not a50%
compute reduction. Both have two static block barriers; all functions are
audited to their complete ELF byte extents, including every return. All25native
function bodies and complete metadata remain exact to R606's selected image.
The candidate adds one function; its wave32/block256/full argument records match.

The32KiB compute panels do **not** set the final LDS size: the original eight
32-token convolution transpose slices require36KiB. The descriptor actually
reserves224VGPR. Neither lower used registers nor these descriptors establish
hardware occupancy or a speedup.

## Charged instruction payload per2048input chunk

The original Q8 storage is44,564,480bytes. Both geometries issue713,031,680bytes
of source weight payload across16token tiles. Input payload rises from
671,088,640to1,342,177,280bytes because the feature grid doubles64to128blocks.
These are source-derived instruction payloads, **not measured DRAM traffic**;
cache reuse is unmeasured. The full convolution/output cost also belongs in the
next timed comparison. No bandwidth ceiling or net benefit is assumed.

## Executed CPU checks and remaining GPU gates

- Both actual host entries:128valid shape/alignment arms,2560pre-enqueue
  refusals and256sticky-failure checks per test mode. Projection/boundary grids,
  all12projection arguments, stream and zeroed attention frame are checked.
-2,621,440original-block offsets and41,943,040phase/code-load coordinates per
  mode match independent64bit source addresses, including the final row/stage.
  Every quant block has exactly one owner in each geometry.
-32full/tail output-coordinate maps cover every cell once; two missing-lane
  defects are refused. Native tails and32token convolution boundaries remain.
- Normal and ASan/UBSan/LSan runs all exit0. Local CPU peak79.5C under98C;
  compilation and tests run with GPU visibility masked. No model forward occurs.
- Four wrong envelopes are refused by actual HIP template instantiation:
  address mode,feature tile,wave partition and missing private qualification.
- Seven historical preprocessor paths remain token-exact. Complete selected
  functions/full metadata are compared, not only the changed symbol.

Next, link this exact object to the retained full-array/FP64/history/graph
qualifier. The new128feature grid must be verified explicitly in eager and
captured/replayed calls. Compare complete operators with the current buffer
parent in the same binary, alternating order, equal conditioning and all samples.
Only useful, numerically qualified results proceed to actual-model PP2048/TG128
through the shared core. No candidate model caller or default is admitted here.

[CPU/static receipt](../../../../../development/validation/qwen-ssm-q8-tile128-preparation-2026-10-30.json).

## Subsequent R608 result

The immutable object has now passed the actual complete GPU numerical/graph/
loaded-image gate. Its complete-operator latency regresses80.208%;it stays OFF.
The preparation-only statements above describe R607's scope,not a current claim
that the candidate remains untested. [Full R608 result and all samples](SSM-Q8-TILE128-COMPONENT-R608.md).
