<!-- SPDX-License-Identifier: MIT -->
# Attention matrix input source conversion

The current `4f63be95` attention source now compiles and links on `.158`.
Static PTX for standalone BF16 uses 64 MMAs, 52 matrix loads, one matrix
store, six vector FP32 partial stores and the same selected counts as BF16
storage. Selected KV8 standalone/storage likewise retain 64 MMAs, eight
matrix loads, three matrix stores and six vector FP32 stores. The common
output transport and BF16 numerical producer are therefore present in the
generated PTX. A static comparison with the retained original selected KV8
PTX proves that the final shared writer/read addresses match for all 128 lanes
and cover all 16 KiB once. Its first two global-head ORs equal the native
additions as proved below. Register values, other matrix input layouts,
faults, numerical outputs and throughput remain unverified. Earlier
"uncompiled" descriptions below refer to their source checkpoints.
[Current build/PTX receipt](benchmarks/2026-10-09/mlx-attention-build-4f63be95-r1.json),
[shared output address proof](benchmarks/2026-10-09/attention-shared-output-ptx-proof.json).

The selected quantized chunk source restores the original PTX's shared
accumulator-layout conversion before partial output publication. The latest
edit matches the cached original writer/reader shared addresses exactly,
reusing the retired 16 KiB lower KV arena for all padded heads. It requests
six aligned four-FP32 global stores per lane instead of an average of 24
active scalar stores; four-byte-aligned public output loans retain scalar
stores. An exhaustive HOST mapping check covers every shared and live output
word, but generated-code, numerical and performance acceptance remain open.
The original Python/TTGIR uses additive global head indexing; cached PTX
uses `or.b32` for its first two global heads. The output head base is a sum
of 24- and 12-head strides, hence divisible by four; the OR operands are
0..3. OR and addition therefore produce exactly the same head addresses in
the admitted geometry. LIE keeps the source-level additive indexing. This
closes only that address question, not numerical or full generated-layout
acceptance.
[Latest source receipt](benchmarks/2026-10-09/kv8-partial-output-original-layout-source.json),
[preceding layout receipt](benchmarks/2026-10-09/kv8-partial-output-layout-source.json),
[OR/add address proof](benchmarks/2026-10-09/attention-output-or-add-proof.json).

The selected BF16 storage/multi chunk now selects that same shared output
exchange. Its retained `_chunks_multi` PTX uses the same writer/reader
formulas, vector load/store pattern and additive Python source indexing. This
removes a source transport difference without changing BF16 arithmetic or
the then-separate standalone dispatch. The cached PTX's `or.b32` first-two-head
offsets obey the same 24/12-stride proof above. CUDA values and model
acceptance remain deferred.
[BF16 source receipt](benchmarks/2026-10-09/bf16-partial-output-original-layout-source.json).

The subsequent common-output source removes the remaining legacy standalone
BF16 scalar-store branch. Original Python `_chunk` performs one output store
for all BITS modes; native accumulator logical indexing is unchanged across
these branches. Retained BF16 multi/KV8 PTX supports the selected shared
exchange, while direct standalone BF16 generated layout still needs capture.
[Common-output receipt](benchmarks/2026-10-09/all-chunk-partial-output-source.json).

The later standalone conversion also selects the same BF16 vector/cache/MMA
`chunk_row` as storage and multi. Python standalone `_chunks` and
`attn_multi._chunks_multi` both call the same `_chunk`; the old native packed
kWidth4 BF16 path and its helpers are removed. This changes the standalone
BF16 numerical producer selection. The standalone merge now uses the shared
`merge_row` too. These are source-only corrections; direct standalone BF16
compilation, outputs, faults and throughput remain unverified.
[Chunk source receipt](benchmarks/2026-10-09/all-attention-chunk-source.json),
[merge source receipt](benchmarks/2026-10-09/all-attention-merge-source.json).

The later `f61688ac` build has a
[current QSA/KV8 original/native PTX audit](benchmarks/2026-10-09/kv8-attention-ptx-f61688ac-r1.json).
Its selected MMA and packed-conversion instruction counts agree. The native
fault/alignment/output work and generated memory/register layout remain distinct
acceptance questions. A subsequent source edit combines K/V scale admission;
the [one-file `d3a15261` build](benchmarks/2026-10-09/kv8-attention-build-d3a15261-r2.json)
confirms one fewer selected KV8 fault reduction without changing those
numerical instruction counts. The [edited-source 8K model check](benchmarks/2026-10-09/kv8-attention-native-equality-d3a15261-r1.json)
matches every one of 2048 retained original output IDs. Historical
"uncompiled" statements below describe their original source checkpoints,
not these later builds.

The integrated 2026-10-08 whole-model comparison supersedes the compilation
deferrals in the source chronology below. Its first forward divergence was
localized to KV8 probability-times-value accumulation. In the first attention
layer, all 2048 K/V cache rows and scales match the original, as do the 16
observed query rows, normalization/RoPE parameters and observed chunk maxima
and denominators. The V raw transpose's final word/byte selection paired codes
from different key rows with the correctly selected scales and probabilities.
The corrected selectors preserve the original K visits:
`32*(step/2) + 4*u + 2*(step%2) + 16*part + {0,1}`.
Only code selection changes; cache encoding, scale selection, dequantization,
matrix operations and reactive ownership remain as before. The incremental
production build succeeds; whole-request acceptance is recorded separately in
[forward diagnosis](benchmarks/2026-10-08/native-original-8k/forward-diagnosis.json).

Following `ef68d536`, the selected attention chunk source prepares complete
input fragments and uses original matrix shared-memory instructions. Reference
source is retained TensorFold v0.6.1 at
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`; existing unchanged-original multi
TTGIR/PTX records the BF16 layout and instructions. The historical KV8 artifact
records its distinct kWidth4 order. These files are read as source text;
no artifact is compiled, generated, executed or newly qualified in this increment.

Following `31fd24d5`, BF16 Q/K/V global producers and K shared conversion now
also follow the retained original multi PTX. This corrects the preceding
interpretation of K: its `convert_layout` lowers to two N32 shared exchanges,
each with eight x4 matrix reads. The earlier checkpoint audit stays frozen at
its source identity; this document and the current derivation supersede its
direct/register-conversion interpretation. All new source remains uncompiled.

Following `7cea2b50`, KV8 now restores the entire raw-code/scale layout
conversion before dequantization, original vector Q/P shared reads and packed
FP32x2 arithmetic. The retained historical KV8 TTGIR/PTX supplies its producer
mapping; current v0.6.1 source supplies the selected format/dequantization
contract. The installed current serial/multi specialization remains unaccepted.

The subsequent [complete merge source conversion](CUDA-ATTENTION-MERGE-SOURCE.md)
restores the actual serial-storage/multi partial producers, paired accumulation,
shared denominator conversion and full KV8 H32/output pipeline. Chunk derivation
receipts retain their preceding source hashes. All new source remains uncompiled.

## Actual source path

The same private `chunk_row` serves native standalone, serial storage and
multistream callers. BF16 uses vec8/perPhase1/maxPhase8 Q/V/P shared sectors,
the original K conversion sectors and kWidth2. KV8 uses original vec16 Q/P
sectors, raw scale/code exchanges and kWidth4 numerical order. No format,
public option or fallback is introduced.

| Operand | Current source preparation | Numerical order retained |
|---|---|---|
| Q | Current BF16/KV8 load four eight-channel vectors per lane before shared stores. BF16 uses sixteen x4 matrix reads; KV8 uses the original vector reads. | Existing four A words for each of the sixteen K16 steps. |
| K | BF16 retains sixteen global vectors per lane, then performs two N32 shared exchanges with eight x4 reads each. KV8 converts raw codes/scales, then dequantizes directly in the MMA register layout. | Sixteen K16 steps, two N8 blocks per warp, format-specific B words. |
| V | BF16 retains sixteen global vectors per lane before vec8 shared stores. KV8 transposes raw bytes and scales before register dequantization. Both precede QK. | Same cache IDs, F16 scales, midpoint conversion, BF16 boundary and masked zeros. |
| P | BF16 uses four x4 matrix loads; KV8 uses original vector reads. Complete A inputs precede PV. | Same F32 softmax and BF16 probability boundary, four ordered K16 steps. |
| BF16/KV8 P store | Packed `cvt.rn.bf16x2.f32` and x4 `stmatrix` follow the original current BF16/historical KV8 instructions. | Same two packed probabilities for each MMA row/column pair. |
| BF16 V read | Sixteen transposed x4 matrix loads produce both K16 halves of each K32 panel. | Same V words and existing outer K16/inner N8 MMA order. |
| KV8 V | Full raw transpose, scale conversion and FP32x2 dequantization produce complete register B pairs before QK. | Original even/odd kWidth4 order; no BF16-layout substitution. |
| Standalone BF16 | Selects the same vector/cache/MMA body as storage and multi. | The pinned Python standalone and multi wrappers call the same `_chunk`. |

BF16 inter-pass barriers retire K reads before the next exchange; V's admission
barrier retires the final K reads before V overwrites the same tile. KV8 barriers
retire each raw exchange before reuse, then all raw readers before P storage.
V fault detection precedes QK.
BF16 K exchanges borrow the first 16 KiB of the existing 32 KiB KV shared tile;
BF16 shared declarations remain unchanged. KV8 Q occupies bytes16384..24575;
raw codes/scales use bytes0..16383 and P later reuses bytes0..2047.

| Source declarations | Previous bytes | Current bytes |
|---|---:|---:|
| BF16 shared arena | 43008 | 43008 |
| KV8 shared arena | 43008 | 24576 |
| Explicit reduction/softmax arrays, either format | 448 | 448 |

KV8 source declarations decrease by18432 bytes, to25024 bytes including those
explicit arrays. This is source accounting, not compiled allocation, occupancy
or measured performance. The historical original KV8 artifact declares24576
bytes with additional reduction reuse that this guarded native source does not
claim to reproduce.
Complete global/register tiles change live ranges; actual registers, spills and
occupancy are unaccepted until the deferred compiler/resource campaign.

## Lane and sector mapping

For plain BF16 A, lane rows are `lane %16`, and each upper half-warp selects
the next K8 sector. The four returned words keep M0/K0, M8/K0, M0/K8, M8/K8
order. Shared addresses use `row*width + (column XOR ((row%8)*8))`.

Plain V transposed x4 reads use rows `K32_base+lane` and one aligned N8 column
block. Returned words 0/1 feed the first K16 MMA and words 2/3 feed the next.
Plain P matrix stores address rows `lane%16` and columns
`warp*8 + (lane/16)*32`; their four packed registers preserve the existing
MMA result coordinates. All 128 launched threads participate. The selected
SM121 target supports these instructions; no older-platform support is claimed.

For BF16 K conversion, `t=threadIdx.x`; byte-sector bases derived from original
PTX address construction are:

```
write = (((t<<6)&7680) | ((t&7)<<4)) XOR ((t&96)>>1)
read  = ((t&7)<<11) | ((((t&7)<<4) | ((t&96)<<2)) XOR ((t<<1)&48))
```

Pass `j` stores global vectors `8*j+2*row+sector` at
`(sector ? (write XOR 64)+8192 : write)+128*row` for rows 0..3.
After the CTA store barrier, matrix inputs use
`(read XOR (64*sector))+512*quarter`; returned x/y and z/w feed K16 steps
`4*quarter+2*sector` and the next step, respectively, in N32 block `j`.
Both passes finish before V storage reuse. BF16 global K/V rows are
`warp+4*i`, columns `lane*8`, with causal masks and sparse IDs applied before
loads. Public four-byte-aligned loans keep their existing scalar fallback.

## KV8 raw producer and vector operands

The selected `4f63be95` KV8 shared-address proof enumerates all 128 lanes
against the retained original `_chunks` PTX and current source/PTX hashes.
Both K raw-code passes use the same 8192-byte writer geometry; V raw-code
writers and readers each touch every byte of their 16 KiB arena once, with
matching per-lane addresses. K/V scale store/read address bases also agree.
The proof is limited to addresses: matrix instruction register values, scale
matrix contents, numerical results and dynamic instruction cost remain open.
[Executable check](../tools/verify_attention_kv8_transport.py) and
[JSON receipt](benchmarks/2026-10-09/kv8-transport-address-proof.json).

An additional symbolic check follows each K/V code and F16 scale label from
its global `(key, dimension/group)` coordinate through these shared layouts
and the selected MMA B-register pairs. It covers 16,384 code coordinates on
each side plus 2,048 K and 16,384 V scale coordinates, all without mismatch.
The `ldmatrix.x4` row/address distribution and `stmatrix.x1` 8x8 B16
fragment distribution use the [NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)
definitions. This proves source-level operand selection, not compiled GPU
values or numerical throughput. [Executable operand check](../tools/verify_attention_kv8_operands.py)
and [receipt](benchmarks/2026-10-09/kv8-mma-operand-coordinates.json).

K/V scales load four F16 values per lane from row `base+t/2`, groups
`4*(t%2)..4*(t%2)+3`. K scale vectors convert through shared vector stores and
loads. V scales use two x1 matrix-store exchanges and retain the final scale
register tile. Codes load eight sixteen-byte vectors per lane from rows
`base+t/16+8*i`, column `16*(t%16)`, before any shared conversion.

K raw bytes undergo two N32 exchanges with x4 matrix reads. V raw bytes undergo
the complete original byte-store transpose followed by scalar word reads.
Dequantization then operates on final operand registers, with ordered
`(signed_code+0.5)*F16_scale*0.0078125`, separate FP32x2 add/multiplies and
packed RN BF16 conversion. Valid-row masks precede cache addressing and sparse
ID loads; invalid rows have zero codes and scales. Scale/nonfinite guards and
candidate publication rules remain LIE additions.

KV8 Q/P shared addresses use
`row*width + (column XOR ((row%4)*16))`. For each K32 group, lane group
`g=lane/4` and `u=lane%4` read two words at rows `g,g+8` and columns
`K32_base+4*u` and the next K16 sector. These `ld.shared.v2.b32` reads feed
the original even/odd K16 visits. P uses the original x4 matrix-store addresses
and reuses raw space only after its final CTA retirement barrier. End-of-tile
barriers retire P readers before the next raw producer writes.

A hash-pinned exhaustive comparison of the retained original `_chunks` PTX
register chains with current native source passes all 5,760 Q/P address
comparisons over 128 lanes. It checks the four Q vector stores, all Q A-reader
vectors, the P `stmatrix.x4` row address and all P A-reader vectors. Q stores
cover its 8192 shared bytes exactly once; Q/P readers cover their respective
8192/2048-byte tiles. It does not verify the values that `stmatrix` stores,
generated register contents or arithmetic.
[Reproducer](../tools/verify_attention_kv8_qp_addresses.py) and
[receipt](benchmarks/2026-10-09/kv8-qp-shared-address-proof.json).

A further symbolic check follows the source Q vector values and packed P
probabilities through the shared tile and the documented `stmatrix.x4` fragment
distribution into all selected MMA A registers. All 16,384 Q and 4,096 P
coordinate comparisons pass, including the 4,096 Q positions masked to zero;
the P producer covers each of its 1,024 BF16 cells once. The K positions in
these A registers agree with the independently checked K/V B-register
positions. This narrows the selected KV8 gap to actual generated register
values, numerical arithmetic/fault behavior and measured throughput. It does
not establish those results. [Reproducer](../tools/verify_attention_kv8_a_operands.py),
[receipt](benchmarks/2026-10-09/kv8-mma-a-operand-coordinates.json),
[NVIDIA PTX fragment semantics](https://docs.nvidia.com/cuda/parallel-thread-execution/).

The chosen FP32x2 instructions are documented for SM100+; that supports the
selected SM121 source choice but does not establish installed SDK acceptance.
[NVIDIA PTX instruction documentation](https://docs.nvidia.com/cuda/parallel-thread-execution/).

## Preserved and remaining scope

QK/PV MMA instruction and accumulator order, score scale, softmax reductions,
rescaling, exponential/division/H32 helpers, F32 partials and BF16 output remain.
Source now rescales the accumulator before the P BF16 store, then updates the
denominator after PV, following the original independent-operation sequence.
Chunk512/tile64, four warps, compact scratch, causal/sparse IDs and kernel grids
stay. Shared completion, C17 scheduling/resource ownership, HOST workers, public
ABI, stream/event/allocation owners and persisted State are unchanged. Earlier
V fault detection can suppress work sooner; failed candidates remain unpublished.

The generated original/native K conversion, global vectorization, exact shared
barrier/store schedule, matrix addresses/register packing, current serial
specialization and installed compiler math remain acceptance gates. Current
KV8 serial/multi generated artifacts must be compared independently of the
historical producer text. This source conversion does not establish complete generated
pipeline identity, whole-model numerical parity or a throughput gain.

Builds, preparation, all tests/sanitizers/SDK/GPU/model/remote runs remain
postponed by the owner's instruction. Deferred grouped acceptance must compare
both key formats, partials/outputs, tails/guards, actual memory/race behavior,
generated register/local/shared footprint and original model intermediates/tokens,
then repeated matched prefill/decode performance. Historical receipts retain
their exact preceding source identity.

[Current KV8 source derivation](../third_party/tensorfold-attention-kv8-source-audit.json),
[preceding frozen BF16 producer derivation](../third_party/tensorfold-attention-cache-source-audit.json),
[preceding frozen matrix derivation](../third_party/tensorfold-attention-matrix-source-audit.json),
[conversion checklist](ALGORITHM-PARITY.md#source-conversion-and-integration-checklist),
[preceding layout/constants source](CUDA-PLE-ATTN-SOURCE.md).
