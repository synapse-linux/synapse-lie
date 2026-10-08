<!-- SPDX-License-Identifier: MIT -->
# Attention matrix input source conversion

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

## Actual source path

The same private `chunk_row` serves native serial storage and multistream
callers. BF16 storage/multi uses vec8/perPhase1/maxPhase8 Q/V/P shared sectors,
the original K conversion sectors and kWidth2. KV8 and legacy standalone retain their existing packed sector mapping
and kWidth4 numerical order. No format, public option or fallback is introduced.

| Operand | Current source preparation | Numerical order retained |
|---|---|---|
| Q | BF16 loads four eight-channel vectors per lane before vector shared stores; sixteen x4 reads prepare the complete register tile before QK. | Existing four A words for each of the sixteen K16 steps. Packed Q producer stays. |
| K | BF16 retains sixteen global vectors per lane, then performs two N32 shared exchanges with eight x4 reads each. | Sixteen K16 steps, two N8 blocks per warp, same B words. Packed K producer stays. |
| V | BF16 retains sixteen global vectors per lane before vec8 shared stores and QK; packed load/dequantization also precedes QK. | Same cache IDs, F16 scales, midpoint conversion, BF16 bits and masked zeros. |
| P | Four x4 matrix loads prepare the complete A register tile before PV. | Same F32 softmax and BF16 probability boundary, four ordered K16 steps. |
| BF16 P store | x4 `stmatrix` replaces scalar shared stores in current BF16 storage/multi. | Same two packed probabilities for each MMA row/column pair. |
| BF16 V read | Sixteen transposed x4 matrix loads produce both K16 halves of each K32 panel. | Same V words and existing outer K16/inner N8 MMA order. |
| KV8/legacy V | Existing packed B pairs are retained before QK. | The preceding even/odd K32 visit order stays; no BF16-layout substitution. |

BF16 inter-pass barriers retire K reads before the next exchange; V's admission
barrier retires the final K reads before V overwrites the same tile. Packed K
retains its preceding explicit reuse barrier. V fault detection precedes QK.
BF16 K exchanges borrow the first 16 KiB of the existing 32 KiB KV shared tile;
the Q/K/V/probability shared-array declarations remain unchanged in size.
Complete global/register tiles change live ranges; actual registers, spills and
occupancy are unaccepted until the deferred compiler/resource campaign.

## Lane and sector mapping

For plain BF16 A, lane rows are `lane %16`, and each upper half-warp selects
the next K8 sector. The four returned words keep M0/K0, M8/K0, M0/K8, M8/K8
order. Shared addresses use `row*width + (column XOR ((row%8)*8))`.

For packed A, the preceding K16 visit selects
`(step/32)*32 + (step%32)/8`; the upper half-warp advances 16 logical columns.
The existing packed permutation turns these into aligned K8 physical sectors.
The resulting four matrix words replace the preceding scalar pairs in place.
This retains kWidth4 order without changing cache encoding or global coordinates.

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
specialization and installed compiler math remain acceptance gates. The
KV8 direct-register V producer is still represented by native shared staging
and retained pairs. This source conversion does not establish complete generated
pipeline identity, whole-model numerical parity or a throughput gain.

Builds, preparation, all tests/sanitizers/SDK/GPU/model/remote runs remain
postponed by the owner's instruction. Deferred grouped acceptance must compare
both key formats, partials/outputs, tails/guards, actual memory/race behavior,
generated register/local/shared footprint and original model intermediates/tokens,
then repeated matched prefill/decode performance. Historical receipts retain
their exact preceding source identity.

[Current source derivation](../third_party/tensorfold-attention-cache-source-audit.json),
[preceding frozen checkpoint derivation](../third_party/tensorfold-attention-matrix-source-audit.json),
[conversion checklist](ALGORITHM-PARITY.md#source-conversion-and-integration-checklist),
[preceding layout/constants source](CUDA-PLE-ATTN-SOURCE.md).
