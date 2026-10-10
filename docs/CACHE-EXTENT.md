<!-- SPDX-License-Identifier: MIT -->
# Logical context and physical cache reserve

The complementary [shared cache-storage owner](CACHE-STORAGE.md) now implements
dynamic initial/grow/shrink byte ownership in HOST controls. Six CTest
executions and108 unchanged-original comparisons pass, including byte/order/
peak equality and checked async failure retirement. It is not yet selected by
model state. Actual cache loans must first be separated from fixed numerical
QSA/chunk workspace strides; current GPU inference still allocates its final
extent and preceding GPU evidence does not qualify this new owner.

The fresh current-source C1/128K GPU witness now qualifies admitted reserve7,
physical limit262151 and QSA score stride65538 against unchanged original,
with all2090 complete fields/2.83GB and original dispatch unchanged. This is
admitted-limit/stride parity; original actual cache allocations still grow from
256 rows while native allocates its final extent. Whole growth/memory/batch/
performance gates remain. [Fresh selected-model receipt](CUDA-QWEN-PATH.md).

The selected original-cycle bench now preserves the frozen TensorFold profile's
seven reserved positions. `--context` remains the logical prompt/reply token
limit. Physical cache positions and QSA block stride include that reserve:

| Logical positions | Reserve | Physical positions | QSA stride (ratio4) |
| ---: | ---: | ---: | ---: |
| 8192 | 7 | 8199 | 2050 |
| 65536 | 7 | 65543 | 16386 |
| 131072 | 7 | 131079 | 32770 |
| 262144 | 7 | 262151 | 65538 |
| 1048576 | 7 | 1048583 | 262146 |

These are allocation/shape calculations. Actual model execution, memory fit,
context quality and performance at1M remain unqualified.

The original source is TensorFold17c73e189f5e6a5304cda7ea37f086f9c49b4788
with recipe4c0dea8ebe93a1d445d6a716b5a38995ff6e9362. Its `Geometry.needed` and
`Plan.receipt` use `max(minimum_slots, window + reserve)`. The Qwen engine
sets reserve to `depth + 1`; the frozen default depth6 therefore supplies7.
The full immutable import and original license remain in
`third_party/tensorfold-v061-path`; no upstream source is edited.

`lie_cache_extent_plan` is independently authored MIT C17 in the shared core.
It computes physical positions and rounded block counts without allocating,
reading weights or depending on a model, platform, HTTP or device runtime.
Zero logical/block rows and U32 addition overflow refuse before output mutation.
The numerical adapter's physical bound is1M+16; owned state/session logical
limits remain1M. The maximum reserve16 follows original depth15 plus one.

Additive `*_reserved` state/cycle/graph/session/execution constructors preserve
all existing public structure layouts and execution ABI3. Old constructors use
zero reserve. Options and execution binding capacity remain logical. State
plans KV, scales, index, pooled and optional RoPE storage at the physical extent.
The original-cycle graph charges corresponding scratch, builds numerical
descriptors at that extent and validates both logical and physical state
geometry before holds or table mutation. Multi tables contain the current
physical cache loans. Actual stream endpoints retain the logical bound;
canonical multi descriptors use physical capacity to validate their strides.

Current/next-piece I/O, the common wake, candidate history, explicit whole-window
acceptance and asynchronous GPU acceptance retain their preceding contracts.
The reserve adds no inference thread, stream, wait or per-step allocation.
The bench consumes this same core planner and selects reserve7 explicitly for
the frozen original profile; its eager path retains reserve0. Plan JSON adds
`cache_reserve_positions`, `cache_physical_positions` and `qsa_block_stride`.
Physical positions are storage extent, not accepted tokens or resident bytes.

20 focused CTests pass GCC Debug, Clang Release and ASan/UBSan/LeakSanitizer:
60 executions.432 new unchanged-original geometry/shape comparisons pass,
with54 previous future/staging/gather comparisons retained:486 total. The
native metadata matrix has144 cases per configuration: logical1..1M,
reserves0/1/7/16, minimum0/256 and BF16/KV8. The oracle executes unchanged
`Geometry`/`Plan`, `AttnScratch.__init__` and `State.__init__` bodies with shape-only
tensor objects and explicit KV/GDN allocator stubs. It compares physical
positions, index/pool extents and allocated QSA score strides; it performs no
tensor math, real tensor allocation or CPU/GPU model forward.

Real C owner/stub tests cover144 graph combinations per configuration:
8192/256K/1M, reserves0/7/16, BF16/KV8, prefill/decode and1/33/257/513 rows.
Mismatch and logical-padding refusals precede holds/table mutation. State
owners accept a full logical window then refuse the next token, despite extra
physical storage; original cycle budgets refuse before CUDA resource creation.
Generation retains the same current/next wake/history/cancel/failure behavior
through the reserved execution binding. Bench metadata verifies256K and1M.

The [source/artifact-bound receipt](benchmarks/2026-10-06/read-ahead/cache-reserve-host-qualified.json)
binds86 sources,60 binaries and59 raw files. Raw controls are persistent under
`evidence/cache-reserve-host-r3` and `evidence/cache-reserve-san-r3`. Preliminary
controls remain in their own earlier directories. Offline receipt assembly
initially exits1 on integer-versus-list case counts; its original failure and
corrected exit0 remain under `evidence/cache-reserve-receipt-r1/r2`.

This closes the stated HOST reserve/stride contract. Full memory parity remains
open: native state still allocates its admitted final cache rather than original
initial256 rows and8192-step growth. Shared decode buffers35 rows, per-state
GDN scratch7 rows, converged prefill2083 rows, convolution/PLE storage choices,
small-context unused QSA scratch, transfer placement and broader batching still
need alignment. A fresh source-bound ARM64/SM121 SDK and actual-model comparison
must qualify this updated mapped-PLE/reserved-cache path. Historical model
witnesses retain their older source/physical capacity and are not reused as
qualification of this change. Whole algorithm and performance parity remain open.
