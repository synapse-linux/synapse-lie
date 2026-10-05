<!-- SPDX-License-Identifier: MIT -->
# Original GDN multi front/back and host tables

This additive implementation imports the **complete** pinned original
`qwen4_exp/cuda/gdn_io.cu` numerical namespace, connects it to the already
qualified original tree entry in C17 order `front → tree → back`, and translates
`gdn_multi.Tables`/`keep` host metadata. Private SM121 compilation, host fixtures
and complete original/native GPU operator bytes pass. It is not selected by the
current model executor. Full multi-round ownership and the complete model/
performance comparison remain required.

The subsequent [shared pending-row owner](PENDING-ROWS.md) now implements
stable accepted-prefix/parity ownership and retained C17 Tables binding.
Original786-round HOST comparisons pass; that component has not yet been
selected by the actual CUDA model or qualified with model/device completion.
The numerical GPU evidence below retains its original source/runtime scope.

## Complete source fidelity

All upstream identities are from TensorFold
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`:

| Original source | Complete SHA256 |
| --- | --- |
| `qwen4_exp/cuda/gdn_io.cu` | `fd834e01a4cb181290312bdc02c753518044ce8cf419ac603beb5b13d1e2f63c` |
| `qwen4_exp/cuda/gdn_multi.py` | `8f9721bf2510b312c475d107637e0ee3fba427205d305947a6031700367e90d4` |
| Shared `cuda/kernels/gdn.py` | `84c8cebbadd11fc676ab15757d345ec7db150033e958a37ca2e3db62457264bf` |

`tools/import-gdn-io-kernels.py` compares every byte of the entire original
numerical namespace. Removing the two immutable early guards and their template/
signature parameters reconstructs that whole namespace, SHA256
`da1158beba06bca2a31397589afccb61c83c98b25487bbb53966f2d6196d453c`.
The native translation unit SHA256 is
`4b5b3299521a247ae32b18f586e0bba9ea73024fd765d48a8c01922d272254b1`.
Its complete C ABI wrapper, pointer mapping, device admission and launch code
are independently hash bound. Original NK8/NV24 and NK16/NV48 selections keep
exactly128 GPU threads per block and `-O3 --fmad=false`.

The import preserves convolution tap order, BF16 SiLU/rounding, F32 Q/K warp
normalization, G/BETA rounding, back RMS normalization, gating and group32 sums.
No alternative reduction, arithmetic approximation or partial numerical helper
substitution is introduced. CUDA templates remain C++; public descriptors,
host packing and round composition are C17 and contain no Torch/ATen types.

The copied numerical namespace and translated host packing retain Apache-2.0
with the unchanged upstream LICENSE/NOTICE under
`third_party/tensorfold-v061-path`. New checked contracts, CUDA wrappers,
orchestration and fixtures are first-party MIT. Existing selected kernels,
upstream source and qualified `.158` artifacts remain unchanged.

## Host table and accepted-prefix contracts

`lie/cuda_gdn_tables.h` exposes additive ABI1 with caller-owned host storage.
Every segment is nonempty, as required by the original `schedule` function.
Packing emits exactly the original flattened arrays:

| Storage | Original order |
| --- | --- |
| I32 | SID[R], WIN[R,4], PLAN[R,3], STARTS[n+1], HELD[n,width], COUNTS[n] |
| I64 | CONV[layers,n], selected committed STATE[layers,n] |

Each segment starts its own convolution window. Tap indices below3 address
that stream's history; the remaining indices address global projection rows.
Chain plans visit each global node in order, with source−1 at each root and−2
for its continuation, destination−1, slots0. Pointer order is layer-major/
stream-minor, with convolution pointers preceding recurrent-state pointers.
The recurrent pointer identifies the original **selected per-layer** bank.

Pending indices are validated against the preceding scratch bank's explicit
`saved_nodes`, never against the current window. Order and duplicates are
preserved; width is at least1 and all padding is zero. Pointers fit signed I64;
geometry, loan alignment/capacity/address wrapping and signed table indexing
are checked before mutation. Layout/pack refusals preserve every output/info;
used output prefixes remain disjoint from inputs and each other, and unused
suffixes stay intact. No allocation or CPU model forward occurs.

`keep_pack` produces each accepted global prefix `range(base,base+kept)` and
the next parity `1-cur`, matching original `keep`. It does **not** flip the
scratch owner or publish device state. Publication requires successful whole-
round GPU completion and acceptance. Cancellations/refusals cannot silently
discard earlier accepted pending rows. In-place prior folds cannot be rolled
back after a device failure; uncertain state requires owner poison/drain.

## C17 numerical composition and reactive boundary

`lie/cuda_gdn_io.h` describes every used device span, stream and immutable host
convolution loan. `lie/cuda_gdn_round.h` composes the original front, tree fold/
window and back entries, validating **all three stages before any submission**.
All stages share rows/head geometry, owner device and stream. Front Q/K/V/G/BETA
bind directly to the tree, tree Y to back, and projection P to both IO stages.
Cross-stage aliases cannot overwrite pending operands, committed RS, convolution
history, normalization weights or host loan arrays.

One immutable device U32 guard is propagated through all three entries. Its
early nonzero path precedes every operand/pointer-table read. Submission failure
stops later stages; success means enqueued work, not completed inference. The
owner retains all device/host loans and the stream until event completion or
failed-owner drain. Enqueue introduces no allocation, thread, host wait or HTTP
dependency. These are reactive ownership rules, not a measured reactive speedup.

## Actual preparation, 2026-10-05

The [source-bound receipt](benchmarks/2026-10-05/dgx-gdn-multi/preparation.json)
records actual exits, source identities and retained development failures.

- Nine focused CTests pass with GCC Debug, Clang Release and ASan/UBSan.
  Each round fixture checks32 geometries/48 refusals and partial-stage failure;
  each table fixture checks original layout/padding and46 refusals. Local LSan
  is disabled only for the editing environment.
- The complete namespace checker passes. Twelve source/launch/guard/pointer/
  head/device/compiler corruptions are rejected with actual exit1.
- The unchanged original Python `Tables`, `keep` and shared plan functions are
  executed from their pinned ASTs. Existing NumPy supplies host metadata only;
  the `to_device` boundary is replaced with host slicing/reshape, without Torch,
  CUDA or model arithmetic. Both GCC and Clang match all506 cases,
  **1,989,350 fields / 8,167,632 bytes** per control, including 36-layer selected
  pointer banks, reordered/duplicate preceding rows and accepted prefixes.
- Strict C17 and public C++17 header syntax pass.

Dedicated `.158` freshly acquires the unchanged persistent EX|NB lease
device66306/inode35395086 for `native-gdn-io-build-r1`, capsule
`cbd628562405cd9b`. SM121 compilation/linking and ARM64 ordinary/ASan-UBSan-LSan
round/tables fixtures finish all five arms/controller0. The private
`libgdn-multi.so` SHA256 is
`2afcc0a477abc6a18429291ab312226eab4a27318c6e27d3bbc2bdffffbc50a5`.
It links the unchanged qualified original tree library, whose ABI header is
checked before linking. Nine new artifacts are hash bound.

All12 capsule,849 original,437 preceding and441 current source files and18
retained artifacts verify before/after the build. Reference STOP/full configuration
and GPU-free postflight pass. Subsequent terminal status finds supervisor3539946
absent, all five arms0 and no errors;23 collected metadata/log records verify
locally. The persistent lease is released, never replaced. No numerical GPU run,
model payload/read/hash/conversion, original extension rebuild, dependency
installation, tuning, foreign signal, model/service selection or publication
occurs. Build success is not GPU numerical equality.

The larger 8K/64K cases here are **host metadata**, not context or numerical GPU
qualification. The prior selected128K proof remains bound to its frozen source,
with the final original pending recurrent candidate explicitly excluded.

## Complete multi GPU qualification, 2026-10-05

The [numerical receipt](benchmarks/2026-10-05/dgx-gdn-multi/qualification.json)
binds the original witnesses, native diagnostic, unchanged numerical libraries,
actual controls and complete local archive/raw comparisons. Original TensorFold
`gdn_multi.Scratch`, `Tables` and `block` execute at the recorded pin. A transparent
test facade calls the unchanged original front/back functions and copies Y to
a separate witness after back; the module binding is restored in `finally`.
There is no numerical replacement or upstream source edit. Diagnostic copies
and waits make these runs unsuitable for throughput measurements.

The 34-case matrix includes NK8/NV24 and NK16/NV48, both scratch parities,
one/three streams, one/two/36 layers, and previous pending rows absent, mixed or
present for all streams. Reordered/duplicate pending rows and selected recurrent
banks varying by stream/layer are preserved. Current chains include lengths1,
2,3,31,33,63,65 and2048; scratch capacity can exceed the current window.
These are operator rows, not complete-model context lengths.

Each packet records complete initial/final bytes for17 fields: projection,
convolution history, both recurrent banks, convolution/decay/bias/norm weights,
shared Q, both K/V/G/BETA scratch banks, per-layer Y/OUT/XS, all I32 tables and
state selectors. Native code invokes the real C17 table packer, compares its
complete I32 output, verifies layer-major selected I64 pointers and submits
the real `front → tree → back` round. The ordinary raw witness includes every
field, including unused bank rows and retained read-only inputs.

Every case performs13 comparisons: ordinary and guarded execution; suppression
with defined operands; suppression with uninitialized operands and pointer
tables; two replays each of ordinary, guard0 and guard1 captured graphs; and
one unchanged guarded graph replayed0→1→0 with reset inputs/states. Complete
fields, defined pointer tables and guard bytes are compared after completion.
The uninitialized suppressed path leaves the defined output/state banks intact.

| Actual native control | Cases | Executions | Exact fields | Compared bytes | Exit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 34 | 442 | 8,364 | 22,347,925,584 | 0 |
| ASan/UBSan/LSan | 34 | 442 | 8,364 | 22,347,925,584 | 0 |
| CUDA memcheck | 34 | 442 | 8,364 | 22,347,925,584 | 0 |
| CUDA initcheck | 34 | 442 | 8,364 | 22,347,925,584 | 0 |
| CUDA racecheck | 34 | 442 | 8,364 | 22,347,925,584 | 0 |
| CUDA synccheck | 34 | 442 | 8,364 | 22,347,925,584 | 0 |

The deliberate expected-output corruption exits99. All four CUDA summaries
report zero errors; racecheck also reports zero warnings. Dedicated ARM64 LSan
is enabled. Local GCC Debug, Clang Release and ASan/UBSan each pass ten focused
CTests, including the C17 parser's19 malformed packets, five seal refusals and
zero CUDA calls. Local LSan is disabled only in the editing environment.
The separate Python archive parser passes three synthetic byte controls and
refuses35 corruptions, including truncation, extra bytes, altered raw witnesses,
duplicate/missing/traversing/symlink/oversize members and changed source binding.
Those CPU fixtures contain opaque bytes, not model tensors or numerical evidence.

### Preserved parser-cap failure and immutable retry

Attempt `native-gdn-multi-qualification-r1`, capsule7ca968784f61c0fd, produces all
34 original witnesses successfully. Its ordinary native arm passes32 cases/
416 executions/7872 fields, then exits125 **before GPU allocation** of case32.
The diagnostic parser initially capped the full field inventory at256MiB;
the actual2048-row/NV48/two-layer case requires439,444,768 bytes. This is a
parser admission failure, not a numerical difference, OOM or thermal stop.
Its controller125 and all preceding outputs/logs remain retained.

Only the diagnostic cap is raised to512MiB, with an allocation-free geometry
regression. Attempt `native-gdn-multi-qualification-r2`, capsule047c6896b0b0fe7f,
verifies/reuses all71 original fixture members from r1 and the same original
extension/flag hashes. No original GPU witness is regenerated. It finishes all
nine arms/controller0 with expected negative99. The numerical libraries remain
`libgdn-multi.so`2afcc0a4… and `libgdn-tree.so`790d0d3f… unchanged.

The initial r2 CTest regex mistakenly names the parser with an `r2` infix,
so those three CTest controls contain nine suites; the parser executable itself
passes directly in each configuration. A corrected focused selector passes
all ten suites in each configuration. Two archive-fixture setup attempts also
retain125: a duplicate evidence-directory name and a tar writer rejecting a
nonzero regular member without a body. Corrected bounded fixtures pass; the
oversize counterexample writes only its malicious header, not a giant payload.

### Complete immutable raw evidence and retirement

Collector capsule d737fbf8c320850e creates separate packets/original/native
archives after qualification, then verifies each under an independent fresh
lease. All six collector/postflight commands exit0. Every collection verifies
68 absent recorded identities; each postflight verifies69 including its preceding
collector. The unchanged lease is device66306/inode35395086 and closes normally.
Original849/preceding437/current441 sources, both qualified capsules,33 retained
artifacts and two r2 diagnostics remain hash bound. Reference STOP/full
configuration and GPU-free observations pass. All transports are reaped before
dependent parsing. No job remains live.

| Complete collection | Members verified locally | Compressed archive bytes |
| --- | ---: | ---: |
| Original initial/final packets | 96 | 2,853,353,704 |
| Complete original raw fields | 96 | 1,508,243,098 |
| Complete native raw fields, including the preceding32 | 128 | 2,415,942,368 |

All320 archive member records verify, including metadata repeated across the
three collections. Local parsing verifies every17-field packet and reconstructs
all34 complete final fields from3,438,142,592 packet bytes. The original raw
witnesses contain1,719,068,168 bytes. Native bytes compare directly with **both**
the independently archived original and reconstructed packet output:
5,157,204,504 bytes including all three sides. Another2,036,144,128 bytes compare
the preserved32 preceding native witnesses, for7,193,348,632 directly compared
raw bytes in total. Archive/source hashes alone are not substituted for these
full byte comparisons.

The local qualification audit exits0 and binds every actual command, source,
artifact, control, transfer, archive and retained failure in the receipt.
No model payload/read/hash/conversion, dependency installation, tuning, foreign
signal, reference restart, model/service selection or publication occurs.
The old preparation receipt and preceding128K model proof remain immutable.
No DeepGEMM code, library or GPU experiment is introduced by this qualification.

## Remaining acceptance

1. Wire sealed uploads, two per-layer K/V/G/BETA scratch banks, stable stream
   identities and selected per-layer committed RS into the actual model owner.
   Retain prior accepted rows through folds, cancellation and completion;
   preserve original convolution/KV/history commit ordering.
2. Requalify the complete model including final original pending state, all
   outputs/logits and independent uninstrumented PP/TG. Attention multi/tree,
   batching/context growth, PLE read-ahead, model graphs and broader context/
   output/quality/concurrency/performance gates remain in the full conversion.

Operator source fidelity, host tables and complete GPU bytes do not satisfy these remaining
model-owner or end-to-end acceptance requirements.

The next selected-model change must preserve the original owner flow in
`qwen4_exp/cuda/multi.py::round`: stage live streams, consume their preceding
accepted-row lists, seal GDN/attention tables, execute the whole forward, sample
and accept, then retain `keep` rows for the following round and commit
convolution/KV/history with `states=False`. Tables and attention-step bindings
are cleared in `finally`; retained rows are keyed by stable stream identity.
Final finished-stream pending rows are discarded by that owner, so a complete
state comparison must explicitly capture the same numerical frontier.

The current `src/cuda_qwen_state.c::resolve` instead flips one global
recurrent/convolution/PLE transaction bank, and
`src/cuda_qwen_graph_contract.c::lie_qwen_graph_linear` binds current/input and
opposite/output recurrent banks. Substituting a tree enqueue there would not
implement the original delayed-fold ownership. The new selected owner needs
per-layer recurrent selection and retained preceding scratch, with event-bound
table/operand loans, original commit ordering and poison/drain after partial
in-place failure. All scheduling/state publication stays in C17 core; no HTTP
ownership or Python production orchestration is introduced by this gate.
