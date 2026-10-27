<!-- SPDX-License-Identifier: MIT -->
# Private single-query attention preparation — R429

Status: source, C17 contracts, CPU/sanitizer tests and static gfx1151 code pass.
There is no candidate GPU launch, numerical qualification, operator timing,
model throughput or default selection in this block. Selected R420 and its
[R421 measured curve](INDEXER-QUERY-REUSE4-MODEL256K.md) remain unchanged;
MTP optimization remains paused.

## Hypothesis and shared implementation

[R428 actual model masks](ATTENTION-MASK-OBSERVER-R428.md) show that four-query
unions process many keys unused by an individual query. One-query packing
reduces source WMMA-call counts at every sampled depth, but increases logical
K/V requests. Those counts justify testing a variant; they do not establish
latency, physical bandwidth, a context cutoff or equivalent floating-point output.

The existing Gufo-f783fedb-derived numerical body is extracted from
`kernels/hip/qwen_flash/attention.hpp` into `attention_wmma.hpp`. Normal sparse
four-query and dense sixteen-query instances still share the original body.
The private `tools/qualification/attention-query-group.hip` adds only sparse
one-query early/late-V instances for 24 query heads, two KV heads, dimension256
and four-token selection blocks. Original F32 Q/gate/output, existing F16 K/V
and fragment conversions, softmax expressions and accumulation are retained.
No model conversion, requantization or additional F32-to-F16 conversion occurs.
Changed query packing can change tile boundaries and softmax rounding; candidate
numerical outputs have not yet been verified.

The private width4 entry forwards the retained original
`lie_hip_qwen_attention_wmma` call. A future GPU fixture must link the exact
R420 `attention.hip.o` for this control, not the rebuilt proof object. Width1
uses the same numerical body with a single query and twelve live rows of a
sixteen-row matrix tile. Its bounded compact list has513 entries; native
four-query capacity remains2052. Existing full-word fallback and causal-tail
logic remain shared. This block does not introduce a second compaction kernel,
modify normal launch selection or change ordinary decode/MTP.

## Private C17 contract

`attention-query-group.h` and `attention-query-group-plan.c` own typed tensor
loans, byte extents and native geometry. Supported rows are1..2048, end position
at most262144 and mask pitch1..2050 words. All required spans, alignment,
overflow and writable-output/plan overlap are checked before publication;
refusal leaves the plan untouched. Optional gate is NULL with zero bytes.
Loans remain borrowed until the caller retires the supplied stream. The HIP
entry enqueues only; numerical/transport completion needs explicit fixture
checks. There is no implicit fallback, allocation or host model forward.

Native `last_only` means the final four-query group, including its partial tail.
The one-query plan preserves exactly that output-row ownership instead of
silently reducing it to the final row. Native early/late policy and two KV-head
ownership remain unchanged. No public production ABI or model selector changes.

## Verified preparation

- Two focused CTests pass, normal and ASan/UBSan/LSan. Each reports76,680,365
  CPU contract/ownership checks, including complete output ownership, partial
  groups, final-group-only mode, span/alignment/alias refusals and plan canaries.
  These checks do not compute model attention on the CPU.
- Rebuilt native code has exactly the same seven kernel instruction extents
  and full argument/resource metadata as the retained R420 object. Whole ELF
  images differ because source/debug information differs; whole-image equality
  is not claimed.
- Both private instances have complete byte-covered disassembly, WMMA and
  128-bit global loads, wave32, block256 and zero scratch/spills.

| Static resource | Native four-query early / late | Private one-query early / late |
|---|---:|---:|
| VGPR count | 231 / 223 | 199 / 191 |
| SGPR count | 41 / 41 | 41 / 41 |
| LDS bytes | 29744 / 29744 | 23584 / 23584 |
| Scratch bytes | 0 / 0 | 0 / 0 |
| Kernarg bytes | 328 / 328 | 328 / 328 |

These are static allocation figures, not achieved occupancy or speed.
The original loaded image is `ab5dbe1f5d59c0d24e2b541556f7c5924b2969f9f611762ca4d09d0148d3f528`;
the final private image is `d9c8c60f1adf7715e5a608e2972fced802b8a1d21131d1bc8cc071bacd2075fc`.
AMD clang22.0.0git targets gfx1151 with HIP/C++20; policy/tests use C17.
Local builds are GPU-masked, nice10/two jobs, thermal bound98C.
The initial LSan ptrace-sandbox failure is retained; unchanged binaries pass
outside that sandbox. Final source rebuild and complete ISA proof exit0.

## Remaining gates

1. Implement an independent full-output GPU fixture and FP64 component oracle,
   with sparse/dense/empty masks, causal tails, partial/final groups, compact-list
   and full-word fallback, early/late-V and out-of-range refusals. Deliberately
   corrupted outputs must fail its reviewer. Pin loaded modules and actual
   arguments, and verify stream/graph retirement.
2. Qualify numerical behavior before complete-operator timing. Include repeated
   K/V, compaction, output writes and every slow sample; fewer matrix calls or
   lower static resources do not qualify latency. No physical-bandwidth ceiling
   has been measured for this candidate.
3. If component gates support continuation, qualify actual original-model
   dispatch/behavior and matched C1 PP2048/chunk2048/TG128 corpus walks. Select
   only a measured phase/context envelope while preserving native fallback.
   The2300PP/37ordinary-AR targets and original precision/task quality stay open.

Evidence root:
`evidence/q2-ar-prefill-recovery-20261019/r429-attention-single-query-preparation`.
[Source/CPU/ISA receipt](../../../../../development/validation/qwen-attention-single-query-preparation-2026-10-27.json).
No new remote admission or release occurs here; the latest closed predecessor
remains R428 strong446511b2.../release45464479....
