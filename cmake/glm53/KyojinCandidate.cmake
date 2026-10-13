# SPDX-License-Identifier: MIT
# Explicit original-GGUF candidate, not a quality-qualified default.
# Include the screened KDA fused-prep variant: its isolated 128K sample improved
# prefill and total time; keep generic/default profiles unchanged pending the
# integrated model run.
# Include decode-only mHC split/collapse after a matched 16K ABBA measured
# +0.224% TG and +0.134% PP; keep it phase-scoped and global default OFF.
# Use the decode mHC RMS/projection partial pass in this composition. It keeps
# a multi-CTA projection grid; the standalone four-wave-per-row path is disabled
# here because fused decode bypasses that matrix dispatch.
# Apply with cmake -C cmake/glm53/KyojinCandidate.cmake -S cmake/glm53 -B <build>.
# Original-IQ2 F16 scale reuse is selected for batched prefill after a matched
# 16K ABBA measured +0.710% PP; the routed loader is not used by AR decode.
# Sparse PV double buffering is prefill-only (tokens > 16): the original-Q2
# 16K ABBA screen measured +1.248% PP, with AR decode effectively unchanged.
# The four-wave/four-split sparse PV variant replaced the two-split variant
# after a matched original-Q2 16K ABBA measured +2.965% PP and flat AR TG.
# Wide paired IQ2 BN128 is selected for prefill after a 16K ABBA screen measured
# +0.234% PP; one-token decode dispatch is unchanged. Long contexts are pending.
# Original-Q2_K down BN64 keeps the packed two-bank pipeline and measured
# +0.530% PP in a separate 16K ABBA screen. One-token decode is unchanged.
# Wave-parallel corrected top-8 routing measured +2.777% PP in batched prefill
# and +6.577% TG in a separate one-token AR comparison at 16K.
# FORCE is deliberate: an existing experiment cache must not silently retain
# scalar decode or disable contributors selected by this named composition.
# Subsequent command-line -D options can still select an isolated experiment.
# Qwen projection prefill/decode switches default ON here for compatibility;
# command-line overrides can keep only the phase that benefits.
foreach(option IN ITEMS
    HIP BENCH MTP MTP_VERIFY_BATCH_HEAD QWEN_PROJECTIONS QWEN_PROJECTIONS_PREFILL QWEN_PROJECTIONS_DECODE
    GPU_SCOPES GPU_SCOPES_PREFILL GPU_SCOPES_DECODE FUSED_DECODE
    GREEDY_DECODE ARGMAX_WAVE_REDUCE QWEN_MMQ BATCH_PREFILL BATCH_FLAT_HC2_ALIAS PREFILL_CHUNK4096
    Q8_DECODE_PIPELINE IQ2_ORDERED_DECODE Q8_DENSE_I8_BK4 Q8_SHORT_ROWS
    HC_FUSED_PREFILL HC_APPLY_FUSED_PREFILL HC_SPLIT_COLLAPSE_DECODE HC_FUSED_DECODE
    BF16_MATRIX ROUTER_MATRIX IQ2_COMPACT_PREFETCH IQ2_SCALE_REUSE
    KYOJIN_KDA KDA_BLOCK_INVERSE KDA_FUSED_PREP KDA_PACK_OUTPUT IQ2_PAIR_BM256
    Q2_DOWN_PACKED_PIPELINE Q2_HALF_OUTPUT ROUTED_SKIP_PADDED_ACT
    INDEX_WMMA INDEX_WMMA_BOUND INDEX_REFINE_DPP
    INDEX_WMMA_M64N128 INDEX_WMMA_DIRECT_TOPK INDEX_SCORE_TILE512
    PV_PACKED_PROBS PV_HEAD64 PV_LDS_DOUBLE PV_4WAVE_SPLIT4 DECODE_INDEX_WAVE DSA_VERIFY_SPLIT
    ROUTE_TOP8_WAVE ROUTE_TOP8_WAVE_DECODE
    DSA_DECODE_SPLIT DSA_DECODE_PAIR_HEADS)
  set(LIE_GLM53_${option} ON CACHE BOOL "Explicit Kyojin candidate composition" FORCE)
endforeach()
set(LIE_GLM53_HC_DECODE_WIDE_WARP OFF CACHE BOOL
  "Superseded by fused decode mHC projection in this composition" FORCE)
foreach(option IN ITEMS
    BF16_GROUP8 Q8_WIDE_F16 Q8_WIDE_I8_BK4 Q8_BK4_WAVE24 Q8_BK4_WAVE16 Q8_BK4_BN64 Q8_BK4_BN256_WAVE16 Q8_DECODE_ROWS2 Q8_DECODE_TRIPLE_GROUPS Q8_DECODE_TRIPLE_LONG
    IQ2_PAIR80 IQ2_PREFETCH_DEPTH2 IQ2_PREFETCH_DEPTH2_BN128 IQ2_ACT_FRAGMENT_PIPELINE IQ2_LDS_TABLE IQ2_ARITH_SIGNS IQ2_ACT_XOR IQ2_UNIFORM_TILES IQ2_LIVE_TILES IQ2_HALF_MID IQ2_SPLIT_PROJECTIONS IQ2_PAIR_WAVE_EPILOGUE IQ2_SORTED_INPUT Q2_DOWN_BM256 Q2_DOWN_WAVE4
    ROUTED_FAST_SWIGLU
    INDEX_CANDIDATE_DIAG INDEX_KEYMAX_PARALLEL INDEX_ROW4
    PV_SUM_IN_PV PV_OSPLIT2 Q8_PLACEMENT_FIXTURE
    KYOJIN_KDA_DECODE_GROUP Q8_RECON_HGEMM)
  set(LIE_GLM53_${option} OFF CACHE BOOL "Excluded from this measured composition" FORCE)
endforeach()
set(LIE_GLM53_IQ2_PAIR_BN128 ON CACHE BOOL
  "Select measured original-IQ2 paired BN128 for wide prefill buckets only" FORCE)
set(LIE_GLM53_Q2_DOWN_BN64_PACKED ON CACHE BOOL
  "Select measured original-Q2 packed BN64 for wide down prefill buckets only" FORCE)
set(LIE_GLM53_INDEX_REFINE_CTA_CAP 256 CACHE STRING "Saved refinement fallback" FORCE)
