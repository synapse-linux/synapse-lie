<!-- SPDX-License-Identifier: MIT -->
# Attention merge source conversion

The current `4f63be95` standalone merge now compiles. Static PTX shows the
quantized standalone and storage merges each use eight matrix loads, eight
matrix stores, 17 barriers, three vector BF16 output stores and 12 paired BF16
conversions; BF16 standalone/storage have the same selected counts with no
matrix conversion and one barrier. This confirms compilation and common
generated operation shape, not current-model numerical or fault parity or
throughput. The later "uncompiled" statement below records its original
source checkpoint.
[Current build/PTX receipt](benchmarks/2026-10-09/mlx-attention-build-4f63be95-r1.json).

The integrated 2026-10-08 model trace supersedes the source-only deferrals below.
After correcting KV8 V coordinates, all 122880 observed attention partial-output
F32 elements match the unchanged original, with matching maxima/denominators,
but some merged BF16 outputs still differ. The explicit RN normalization and
first H32 additions had lost the original reciprocal-multiply/FMA rounding.
Current KV8 storage/multi restores the same boundary already expressed by the
historical standalone helper: round the odd reciprocal product, then fuse the
even product into the sum and difference. Later H32 stages and BF16 cache
normalization retain their preceding operations. The complete native benchmark
builds with this correction; whole-model acceptance is recorded in
[forward diagnosis](benchmarks/2026-10-08/native-original-8k/forward-diagnosis.json).

Following `770bb2ea`, current serial storage and multistream attention share
the complete private `merge_row` producer/normalization/output body, matching
the current original shared `_merge_row`. This increment is source only.
Configuration, compilation, tests and GPU/model execution remain postponed
by the owner's instruction. Whole-engine parity and performance are unaccepted.

The later `d5722a91` source edit also routes standalone BF16/KV8/KV4 through
`merge_row<...,5>` with `(rows,2)` and 128 threads, matching Python `_merge`'s
call to `_merge_row`. Its validated `counts` supplies the dense or QSA key
count. The preceding 24-head scalar body and four-value H32 helper are gone.
This later edit has not been compiled or run on CUDA.

## Reference and actual callers

The current algorithm is TensorFold v0.6.1 at
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`,
`families/qwen4_exp/cuda/attention.py` and `attn_multi.py`. The retained historical
KV8 `_merge.ttgir/_merge.ptx` at the earlier MIT pin
`191188075bca56a7c71074a79375eb4c1cb22e1c` supplies its concrete register/shared
mapping. That text is read-only evidence; it does not qualify current v0.6.1
serial, multistream or BF16 generated code.

Actual `merge_storage` and `merge_multi` already launched `(rows,2)` with128
threads/four warps before this change. Their grids, partial strides, chunk bounds,
plan/chunk status guards and borrowed streams stay. Standalone now uses the
same geometry and body.

| Stage | Current source correspondence |
|---|---|
| Partial output producer | Head `warp+4*j`, channels `lane*8..lane*8+7`, complete F32 vectors; four padded heads masked before loads. |
| Metadata producer | Independent `threadIdx.x%16` head layout, original chunk order and scalar denominator FMA. |
| Output accumulation | Paired F32 subtraction; separate `co*b` multiply followed by paired `o*a+weighted` FMA. |
| Denominator conversion | Transposed64-byte shared table, four denominators read per output head owner. |
| Normalization | BF16 uses `div.full.f32`; current KV8 uses the original normal-range reciprocal and first-butterfly FMA rounding. |
| KV8 H32 | First H2 shares normalization, then local H4/H8, complete four-pass raw shared/matrix conversion, higher butterflies/lane8 exchange, reverse matrix conversion. |
| Output | Original paired H32 scale and RN BF16 packing, eight BF16 channels per vector store. BF16 omits H32. |

The KV8 matrix operations move raw F32 bit halves; their `.b16` operand width
does not introduce an intermediate BF16 rounding boundary. The preceding
four-channel-per-lane normalization pipeline is no longer used by any merge caller.

## Shared conversion and lifetime

For `t=threadIdx.x`, byte offsets transcribed from the retained KV8 PTX are:

```
write = ((t<<4)&1952) | ((t&1)<<6) | ((t<<2)&16)
read  = ((t<<4)&32) + ((t<<5)&512)
        + ((((t<<2)&400) | ((0-(t&1))&2112)) XOR ((t<<3)&64))
back  = ((t<<4)&1920) | ((t&3)<<5) | ((t<<2)&16)
```

Each head pass stores at `write` and `(write XOR64)+2048`, then reads two x4
matrices at `read` and `read+1024`. The reverse pass writes those matrix addresses
and reads vectors at `back` and `(back XOR64)+2048`. CTA barriers retire
denominator and preceding pass readers before each overwrite and publish each
shared stage before its readers. The final uniform fault barrier precedes stores.

BF16 declares64 shared bytes; KV8 declares4096, reusing its first64 bytes for
denominators. Both preceding native merges declared no shared array. These are
source declarations, not compiled footprint, occupancy or throughput results.

## Explicit native differences and deferred acceptance

Only threads0..15 write the denominator table, replacing identical replicated
reference writes. Padded unused heads divide by1 and produce no output. Native
finite/nonpositive guards and uniform KV-group output suppression stay; they
are additional work. Aligned16 output uses vector stores, while public aligned4
loans retain four-word stores. No public alignment requirement is strengthened.

C17 reactive composition, worker counts, allocation/event/stream owners, public
ABI and persisted State stay. Separate MTP/vision fork integration is unchanged.
Current generated address/register/instruction correspondence, division/H32
fusion and FTZ, shared hazards, registers/spills, complete model/token identity
and matched long-context performance remain deferred. The historical reference
was compiled with fusion/FTZ enabled; source expressions do not establish current
assembler behavior. No improvement or exact generated identity is claimed.

[Source derivation](../third_party/tensorfold-attention-merge-source-audit.json).
[Conversion checklist](ALGORITHM-PARITY.md#source-conversion-and-integration-checklist).
