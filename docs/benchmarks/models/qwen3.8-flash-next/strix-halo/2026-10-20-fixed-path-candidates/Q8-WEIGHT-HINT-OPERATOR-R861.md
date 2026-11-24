<!-- SPDX-License-Identifier: MIT -->
# Original-Q8 weight-cache hint: actual operator result R861

## Decision and exact scope

The complete GPU operator qualifies with bit-identical outputs and a small,
consistent latency reduction on **both** reached K2560 shapes. Retain this
concrete ordinary-AR candidate for common-core integration and canonical model
qualification. No arbitrary minimum-gain threshold discards the result.
**The normal R757 model default and MTP remain unchanged. There is no new model
PP/TG measurement or model-quality assessment in this scope.**

Only original Q8_0 weight code/scale load hints differ. Input Q8_1 loads,
34-byte original weight blocks, original half-scale bits, dot products, ordered
F32 rounding/FMA/reduction, one barrier, 2560-byte LDS and 64-thread/two-wave32
CU geometry stay unchanged. No mirror, precision narrowing, model conversion,
requantization, prefill variant or host clock/settings change.

Actual private entry: `lie_qualify_q8_weight_cache_hint`. The control calls
`lie_qualify_q8_cu_mode`, the selected CU path, rather than an old WGP control.
R858 actually compiled the two numerical HIP objects. R860 reuses those exact
objects, executes their six already-compiled numerical CTests for the first
time, compiles only two fixture-support HIP units, links and passes nine
component CTests. All15 declared CTests, including ASan/UBSan, pass. Imported
objects and test binaries are hashed against the original failed scope.
The complete independent machine/link replay also passes.

## Actual operator measurements

All values below are GPU-event **microseconds per complete Q8 call**, not tok/s,
model phase time, CPU wall time or a throughput acceleration percentage.
Twelve measured pairs per shape follow two predeclared warmup pairs. Each arm
uses96 calls over32 three-bank graph replays, with the same eight conditioning
replays. Both first-arm orders are balanced and every sample is retained.
Copies, full-array oracle and archive I/O are outside the event timing.

| M, K=2560 | Selected CU us | Hinted CU us | Latency change | Improving pairs |
| --- | ---: | ---: | ---: | ---: |
| 16384 | 190.164766 | 189.735030 | -0.225981% | 12/12 |
| 13312 | 155.436618 | 154.522060 | -0.588380% | 12/12 |

| M | Native sample range us | Candidate sample range us | Native-first latency change | Candidate-first latency change |
| --- | ---: | ---: | ---: | ---: |
| 16384 | 190.017700–190.450172 | 189.423958–189.971030 | -0.268598% | -0.183369% |
| 13312 | 155.232737–156.466038 | 154.386500–154.701084 | -0.602962% | -0.573812% |

Every measured paired comparison improves, including both order strata. This
is an accepted operator-level observation, not a predicted whole-model gain.
The single run does not characterize other shapes, multiple rows, speculative
verification, prefill, all context lengths, different devices or cache histories.
Those paths retain their existing fallbacks. Cache flags and these times do
not measure physical DRAM traffic, residency, achieved occupancy or a hardware
bandwidth ceiling.

## Numerical, graph and loaded-image evidence

The actual fixture and independent saved-array CPU replay pass:

- 103 complete native/candidate output-array pairs, with exact bits and guards;
- 19 independently encoded operand cases and19 deliberately corrupted-output
  controls rejected by the reader;
- 76 FP64 witnesses, retaining the original Q8 oracle/tolerances. The recorded
  maximum absolute native-to-FP64 difference is0.4742670059, not zero; no new
  rounding contract or accuracy gain is claimed;
- 168 complete timed-array checks, three changed-input replays and21 refused
  invalid bindings;
- five captured graphs,14 nodes,nine dependencies and42 actual pointer
  arguments, with original one-row,64-thread geometry in both arms;
- the complete images actually loaded by HIP match the expected control and
  candidate bytes, not just symbol names or the host executable.

| Actual image | Bytes | SHA256 |
| --- | ---: | --- |
| Selected-CU control | 56736 | `a531692dbdb635a827c7893a0d61fa0c77589f8407efe268b0e4d91c5cda0b5f` |
| Weight-hint candidate | 57144 | `11f5bfe778970184722205bdc64369d2f4110db557618efeafdbc06f5dee9a04` |

Both full machine functions are1032 bytes/175 packets, with36 used VGPR,
40 descriptor-reserved VGPR,11 SGPR,2560 LDS and zero reported scratch/spills.
The selected control function is byte-identical to the retained R840 reference,
including its numerical descriptor/ABI controls. The actual candidate differs
only in ten instruction words, each XOR0000A000, at weight global loads.
No instruction, address operand, reduction or scheduling packet is changed.
The actual source-linked pre-optimization compiler IR has two non-temporal
sites: i32 original codes and i16 raw scales, both aligned2. The saved pointer
chain traces both helper calls to kernel argument0, the weights, and not
argument1, the activations. This source/IR/ISA combination establishes the
address domain; `slc dlc` flags alone would not.

Actual pinned ROCm LLVM22 disassembles the four saved compiler-bitcode modules.
The local system LLVM cannot read them (`Invalid record`); that failed check
is retained and is not substituted for the actual compiler-tool result.

## Preserved build and checker failures

R858 compiled both numerical objects and six CPU executables, then build exit1
at the mandatory audit target. Ninja had already created the output directory
because `audit.json` was a declared output, while the auditor correctly required
exclusive creation. The fix puts Ninja's stamp outside the evidence directory
and touches it only after successful audit. R860's actual configured Ninja
recipe contains this fix; R860 directly audits imported objects rather than
repeating their numerical compilation. A fresh end-to-end producer rebuild of
the corrected `ALL` target is not claimed.

The original CMake dependency did **not** guarantee numerical compile order
under Ninja; R858's candidate compile appears before control compile. Acceptance
instead verifies the selected reference and actual full control before comparing
the candidate. No retrospective control-first compile claim is made.

R859 configures correctly, then its full audit exits1 at the reference function:
ROCm LLVM22 spells the signed dot `v_dot4_i32_iu8 ... neg_lo:[1,1,0]`, whereas
local LLVM23 uses `v_dot4_i32_i8`. Every machine byte is identical. The reader
now accepts exactly those signed forms and rejects changed/missing signs.
Actual saved LLVM22/LLVM23 text agrees; the expanded real-reference test passes
63 negative controls, including the two sign cases. Original nonzero receipts
remain unchanged. There is no numerical recompilation to hide either failure.

Local R859 preparation also retains a package-path-selector error and a missing
local manifest variable before any remote action, and a denied sandbox SSH
attempt before successful authorized read-only preflight. The IR proof's first
record-writing attempt had a relative/absolute path-label mismatch after its
assertions; its excerpt remains saved and the corrected small record is
retained. None is a numerical or performance failure.

## Ownership, receipts and collection

| Scope | Original operational passed | Frozen plan SHA256 | Strong closure SHA256 | Release SHA256 |
| --- | --- | --- | --- | --- |
| R858 | false | `77655f90106890f2d05f0009604289e9459df1b160ceade92f2bcdb6b7200b57` | `395055f83101a41cfa576f421b6af7fef640462fd2f1d79aee443950d5ff310a` | `31983debda10c07dfaecc68127768bad636b3ccf36d2dcd4c865840a90546baa` |
| R859 | false | `dbe44d8ab9d456a70124fe7c809947bcfaedadd70eea5b56088620ab5776d475` | `52deab5e4d562d6ca4061c7d15860577ebdc2c5612128d416e32a4a0ef71d41d` | `877cfe0de27ea81df0a96f60a5c0a1c143189a12e8a1f3c6f6e1ac745d4afc56` |
| R860 | true | `0661527b58065ebc0ab7f3061ba9ca95e4a50faf52cbeb77caceabb151a47ac0` | `a2c3e74e689f39733248f133d7853e1cd148e95b648b5e006e48d8ac64dbb09f` | `5bcb96d42b77819a20430189fdfffbe14f316bdd4e844b29146e10e31e6f63cf` |
| R861 | true | `076ce3f3a9dac534520087a5544f32120ae315e36c3fac774fa1658d5cf14278` | `0120cfe4b7a82432c15b075e37609aff725a0b0aae77ab6bb1a648c0881d5c00` | `ec79d24943a54a3c50e71b287b618db38a84bb927b4b74af607cd294909eae43` |

R861 admits10:23:12UTC under keeper1100950/start144816245 and releases10:23:21UTC.
The fixture, independent review, driver, collection and post-release full-array
CPU replay exit0. All32 artifact hashes verify:31 local metadata/module records
and the complete compressed array archive retained remotely. Uncompressed array
layout is793509064 bytes. Raw arrays are excluded from Git. Both external owned
PID/group scans are empty,KFD is empty,model metadata is unchanged and the
registry tail matches release. Owner-waived FD/port policy remains explicit;
no unacquired lock/port release is invented. No job, waiter,reservation or future
grant remains. Peak GPU49C/CPU72C during R861; all masked build scopes remain
below CPU100C.

## Existing gate checklist, continued

- [x] Actual pinned numerical HIP compilation and complete extraction-neutrality.
- [x] Full machine/ABI/resource audit, signed-tool alias controls and actual IR
  weight-domain inspection.
- [x] Imported-object link, masked CLI/build-info and all15 actual CTests.
- [x] Full GPU arrays/FP64/graphs and actual loaded complete-image identity.
- [x] Balanced complete-operator timing for both reached one-row Q8 shapes.
- [x] Saved-array independent CPU replay, original failures and external closure.
- [x] Bind a private matched model comparison to the existing common C17
  semantic ordinary-AR entry;preserve native unsupported/prefill/MTP paths(R862).
- [x] Actually link matched bench/server/captured clients to the exact object,
  preserve all39 selected images and pass31CTest cases(R863).
- [x] Prove actual model hinted GPU execution and native prefill/invariant
  dispatches in R864:192target calls,real eager/graph API evidence and exact images.
- [ ] Complete the symmetric C17numerical-leaf seam before benchmarking:R865
  source/30host tests pass;fresh target link and runtime witness remain.
  [Actual route and host-path correction](Q8-WEIGHT-HINT-MODEL-ROUTE-R864.md).
- [ ] Run the canonical fixed-prompt PP2048/TG128/chunk2048,C1,cache-off comparison,
  including the supported context sweep, before making the qualified shape
  selection automatic. Keep gains only in the measured phase/context envelope.

- [ ] Deliver an automatic product selection only after model qualification,
  linking current frontends and preserving later HTTP/non-numerical fixes.

No new competing roadmap is introduced. R851–R853 checklists point here; HC's
R857 negative remains separate. Private candidate qualification is not model
promotion. Existing Gufo/MIT provenance on the unchanged numerical body and
materializer is preserved; new audit/integration work is first-party MIT.

Evidence: `evidence/q2-ar-prefill-recovery-20261019/r858-q8-weight-cache-hint-build/`,
`r859-q8-weight-cache-hint-finish/`, `r860-q8-weight-cache-hint-finish/` and
`r861-q8-weight-cache-hint-component/`. In R860, see actual `build/build-receipt.json`,
JUnit files, complete machine/linked-image replay and `post-review/weight-domain-proof.json`.
In R861, see `decision.json`, `verification.json`, the original review, full timing
rows, actual loaded-image report and saved replay transcript.
