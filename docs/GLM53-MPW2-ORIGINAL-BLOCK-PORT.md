<!-- SPDX-License-Identifier: MIT -->
# Port Kyojin's MoE tile schedule to original GLM Q2 blocks

The selected original-antirez-Q2 16K C1 screen runs at 467.560 PP tok/s and
14.480 ordinary AR TG tok/s. At 16,384 prompt tokens, 600 PP tok/s would
require reducing the current 35.042 s prefill to 27.307 s, a 7.735 s or
22.1% reduction. The saved 454 tok/s kernel profile attributes 6.394 s to
routed IQ2_XXS gate/up and 3.914 s to Q2_K down. Those are older-profile
diagnostic costs, not a prediction of savings on the current 467 tok/s build.
They nevertheless put the two MoE matrix families ahead of small producer/
consumer changes such as the measured KDA F16 intermediate, which gave no
16K gain.

## What remains different from Kyojin

Pinned Kyojin `exl3_moe_prefill.cu` `mpw2_gemm_kernel` gives each wave adjacent
output-column tiles, decodes its weight fragments into a wave-private LDS
stage, and reads the resulting WMMA fragments without a block-wide barrier.
The activation operand is shared across the block in two XOR-swizzled LDS
banks; global activation and weight reads are prefetched one to four K steps
ahead. The source explicitly calls out decompression and barrier cost, not
just token-tile geometry. Kyojin's EXL3 bitstream, F16 operands and reported
rates cannot be used as LIE numerical or performance results.

LIE's selected Gufo-derived `mul_mat_q_process_tile` still shares both the
original-block weight tile and the packed Q8_1 activation tile across four
warps. In each K step it loads the weight tile, loads activation data, runs
the integer WMMA dot and uses four block-wide synchronization points before
the next step. The selected IQ2 BN128 and Q2 BN64 policies already reuse a
decoded output row across token tiles. The earlier depth-two IQ2 raw-weight
ring and activation-fragment trials did **not** introduce a wave-private
weight stage or Kyojin's double-buffered swizzled activation flow. Their
negative whole-model results therefore do not measure this structural port.

The original GGUF formats remain IQ2_XXS for routed gate/up, Q2_K for down,
and Q8_1 with its per-block scale/sum for activations. Q2_K's correction
terms and IQ2_XXS's codebook/sign/scale semantics must be carried into the
new WMMA fragment mapping. A raw EXL3 decoder or F16-weight replacement
would test a different model representation.

## Implementation order

1. **Freeze the selected reference.** Use the existing selected 16K physical
   IDs, C1/chunk2048/TG128/cache0/no-MTP contract and current build as
   parent. Refresh the current binary's MoE cost attribution before claiming
   a kernel share: the 10.308 s subtotal comes from the earlier 454 tok/s
   trace. Keep PP and ordinary AR TG separate.
2. **Build a first-party IQ2_XXS prefill specialization.** Start with the
   reached routed gate/up shape, the current stable expert map, and a
   wave-private decoded weight stage. Keep the current Q8_1 pack and all
   codebook/sign/scale arithmetic. Let each wave own two adjacent 16-token
   columns and output-row fragments; share one activation stage across waves.
   The first version uses one-step prefetch, so a measured improvement can be
   attributed to the ownership/barrier change before adding a deeper ring.
3. **Adapt the same schedule independently to Q2_K down.** Keep its original
   block scales, min corrections, the selected packed BN64 reader, and F16
   prefill output/combine boundary. Choose the token and output-row geometry
   from actual GLM Q2 shapes and occupancy, not Kyojin's EXL3 MT128 constants.
   IQ2 and Q2 may select different winners.
4. **Measure the pipeline rather than a single instruction count.** For each
   specialization record static VGPR/LDS/spills, barrier and global-load
   counts, then a GPU component on `.157` with the reached expert/row
   distribution. GPU-masked compilation and CPU fixtures run on `.155`.
   A lower instruction count that raises spills or reduces active waves is
   not a sufficient win. Move to an original-model ABBA 16K comparison only
   after the GPU-masked build and component screen work.
5. **Select by phase and context.** Both switches affect only batched
   prefill; one-token decode retains its own Q2/IQ2 path. Promote even a
   small reliable PP gain without charging it to TG. Preserve actual exits,
   timer validity, raw IDs and independent hashes. Numerical/output-ID
   differences are diagnostics, never an automatic performance veto. After
   the canonical 16K parent improves, check 128K before widening the
   selection; avoid a full context curve for an unqualified small screen.

The concrete kernel decision is whether the original-block decoder can write
the required integer WMMA fragments in a wave-private LDS region with fewer
block barriers while preserving Q8_1 scale application. If that mapping
spills or duplicates too many block loads, test a smaller output-row group
or a hybrid shared-weight/private-fragment variant before abandoning the
schedule. This is the unresolved transfer from Kyojin, distinct from the
already measured tile-width and prefetch-only variants.
