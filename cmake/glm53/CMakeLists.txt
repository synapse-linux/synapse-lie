# SPDX-License-Identifier: MIT
cmake_minimum_required(VERSION 3.21)
project(lie_glm53 LANGUAGES C)
set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
option(LIE_SANITIZERS "Enable address and undefined behavior sanitizers" OFF)
option(LIE_GLM53_HIP "Build the explicit C17 GLM executor with HIP numerical ports" OFF)
option(LIE_GLM53_BENCH "Link the owned GLM provider into the existing synapse-lie-bench" OFF)
option(LIE_GLM53_MTP "Expose the embedded GLM predictor through explicit benchmark MTP admission" OFF)
option(LIE_GLM53_QWEN_PROJECTIONS "Explicit unqualified Qwen Q8_1 projection candidate" OFF)
option(LIE_GLM53_QWEN_PROJECTIONS_PREFILL
  "Select Qwen projection kernels for prefill independently" ${LIE_GLM53_QWEN_PROJECTIONS})
option(LIE_GLM53_QWEN_PROJECTIONS_DECODE
  "Select Qwen projection kernels for decode independently" ${LIE_GLM53_QWEN_PROJECTIONS})
option(LIE_GLM53_GPU_SCOPES "Explicit completed-token GPU submission scope candidate" OFF)
option(LIE_GLM53_GPU_SCOPES_PREFILL
  "Enable submission scopes for prefill independently" ${LIE_GLM53_GPU_SCOPES})
option(LIE_GLM53_GPU_SCOPES_DECODE
  "Enable submission scopes for decode independently" ${LIE_GLM53_GPU_SCOPES})
if(LIE_GLM53_QWEN_PROJECTIONS_DECODE AND LIE_GLM53_GPU_SCOPES_DECODE)
  set(_glm53_fused_decode_default ON)
else()
  set(_glm53_fused_decode_default OFF)
endif()
option(LIE_GLM53_FUSED_DECODE
  "Select fused Qwen decode heads and experts independently of scope measurement"
  ${_glm53_fused_decode_default})
option(LIE_GLM53_GREEDY_DECODE "Reduce greedy decode logits on GPU and return one token" OFF)
option(LIE_GLM53_ARGMAX_WAVE_REDUCE "Experimental wave-local reduction for GLM greedy argmax" OFF)
option(LIE_GLM53_QWEN_MMQ "Compile selected multi-token Qwen matrix numerical candidate" OFF)
option(LIE_GLM53_BATCH_PREFILL "Explicit unqualified layer-wise Flash prefill candidate" OFF)
option(LIE_GLM53_BATCH_FLAT_HC2_ALIAS "Reuse the retired prefill flat buffer as the next HC2 output" OFF)
option(LIE_GLM53_BATCH_STAGE_REUSE "Reuse retired attention/pre-FFN batch storage for temporary DSA planes" OFF)
option(LIE_GLM53_PREFILL_CHUNK4096 "Use Kyojin-style 4096-row outer prefill chunks" OFF)
option(LIE_GLM53_HC_FUSED_PREFILL "Experimental Kyojin fused original-BF16 mHC prefill" OFF)
option(LIE_GLM53_HC_SPLIT_COLLAPSE_DECODE
  "Fuse the original-format mHC split and residual collapse for decode only" OFF)
option(LIE_GLM53_HC_FUSED_DECODE
  "Fuse decode mHC input RMS and BF16 projection using parallel K partials" OFF)
option(LIE_GLM53_HC_DECODE_WIDE_WARP
  "Use four cooperating wavefronts per original-BF16 mHC decode row" OFF)
option(LIE_GLM53_HC_APPLY_FUSED_PREFILL
  "Fuse attention mHC apply with following FFN mHC prefill"
  ${LIE_GLM53_HC_FUSED_PREFILL})
option(LIE_GLM53_KYOJIN_KDA "Experimental BF16 chunk KDA; numerical drift is not qualified" OFF)
option(LIE_GLM53_KYOJIN_KDA_DECODE_GROUP "Group original-Q8 KDA decode input projections under one prepared activation" OFF)
option(LIE_GLM53_KDA_QKV_DECODE_GROUP "Group original-format KDA Q/K/V decode projections under one prepared activation" OFF)
option(LIE_GLM53_KDA_BLOCK_INVERSE "Experimental Kyojin-style block-16 KDA triangular solve" OFF)
option(LIE_GLM53_KDA_FUSED_PREP "Experimental staged one-CTA KDA intra/off-diagonal preparation and block-16 solve" OFF)
option(LIE_GLM53_KDA_PACK_OUTPUT "Experimental prefill KDA norm and Q8_1 output packing in one pass" OFF)
option(LIE_GLM53_KDA_QKV_F16 "Experimental Kyojin prefill-only F16 Q/K/V projection intermediate" OFF)
option(LIE_GLM53_BF16_MATRIX "Experimental compensated BF16 matrix prefill" OFF)
option(LIE_GLM53_BF16_GROUP8 "Experimental eight-token original-order BF16 grouping for index roles only" OFF)
option(LIE_GLM53_ROUTER_MATRIX "Experimental compensated F32 router matrix prefill" OFF)
option(LIE_GLM53_ROUTE_TOP8_WAVE "Prefill-only wave-parallel original GLM router top-8" OFF)
option(LIE_GLM53_ROUTE_TOP8_WAVE_DECODE "Decode-only wave-parallel original GLM router top-8 with batched prefill" OFF)
if(LIE_GLM53_ROUTE_TOP8_WAVE_DECODE AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "Decode-only wave router requires batched prefill dispatch")
endif()
option(LIE_GLM53_Q8_WIDE_F16 "Experimental F16 WMMA for the wide GLM Q8 prefill projection" OFF)
option(LIE_GLM53_Q8_WIDE_I8_BK4 "Experimental four-block I8 WMMA stage for the wide GLM Q8 prefill projection" OFF)
option(LIE_GLM53_Q8_DENSE_I8_BK4 "Experimental shape-selected four-block I8 stage for dense GLM Q8 prefill" OFF)
option(LIE_GLM53_Q8_RECON_HGEMM "Experimental original-Q8 F16 reconstruction and library GEMM on two prefill shapes" OFF)
option(LIE_GLM53_Q8_BK4_WAVE24 "Experimental two-row/four-token wave ownership on exact original-Q8 BK4 prefill shapes" OFF)
option(LIE_GLM53_Q8_BK4_WAVE16 "Experimental sixteen-wave 128x128 original-Q8 BK4 prefill tile" OFF)
option(LIE_GLM53_Q8_BK4_BN256_WAVE16 "Experimental sixteen-wave 128x256 original-Q8 BK4 prefill tile" OFF)
option(LIE_GLM53_Q8_BK4_BN64 "Experimental 64-token tile on exact original-Q8 BK4 prefill shapes" OFF)
option(LIE_GLM53_Q8_SHORT_ROWS "Experimental original-Q8 shared-weight GEMV for two or three MTP rows" OFF)
option(LIE_GLM53_MTP_PREDICTOR_HISTORY "Reuse the first predictor DSA tail for one-token MTP reconciliation" OFF)
option(LIE_GLM53_MTP_PRIME_NORMS "Match one-token nextn normalization during batched MTP predictor priming" OFF)
option(LIE_GLM53_MTP_VERIFY_BATCH_HEAD "Project MTP verification rows through one Q8 batched output head" OFF)
option(LIE_GLM53_Q8_DECODE_PIPELINE "Experimental original-Q8 decode with two independent K-group loads" OFF)
option(LIE_GLM53_IQ2_ORDERED_DECODE "Decode-only ordered packed signs for original IQ2_XXS vectors" OFF)
option(LIE_GLM53_Q8_DECODE_ROWS2 "Experimental original-Q8 K4096 decode sharing Q8_1 input across two output rows" OFF)
option(LIE_GLM53_Q8_DECODE_TRIPLE_GROUPS "Decode-only three-group lookahead for original Q8 K=4096" OFF)
option(LIE_GLM53_Q8_DECODE_TRIPLE_LONG "Decode-only three-group lookahead for original Q8 K=8192/16384" OFF)
option(LIE_GLM53_IQ2_SCALE_REUSE "Experimental original-IQ2 expert superblock scale reuse" OFF)
option(LIE_GLM53_IQ2_COMPACT_PREFETCH "Experimental original-IQ2 compact half bytes and raw prefetch" OFF)
option(LIE_GLM53_IQ2_LDS_TABLE "Prefill-only original-IQ2 code and sign tables staged once per routed CTA" OFF)
option(LIE_GLM53_IQ2_ARITH_SIGNS "Prefill-only arithmetic original-IQ2 parity/sign masks in routed experts" OFF)
option(LIE_GLM53_IQ2_ACT_XOR "Prefill-only Kyojin-style XOR-swizzled LDS activations for paired IQ2 BM128/BN128" OFF)
option(LIE_GLM53_IQ2_UNIFORM_TILES "Prefill-only uniform token-tile schedule for paired IQ2 BM128/BN128" OFF)
option(LIE_GLM53_IQ2_LIVE_TILES "Prefill-only Kyojin mpw2x live-tile specialization for original paired IQ2 BM128/BN128" OFF)
option(LIE_GLM53_IQ2_PREFETCH_DEPTH2 "Experimental two-stage raw-IQ2 prefetch ring for paired BM256 prefill" OFF)
option(LIE_GLM53_IQ2_PREFETCH_DEPTH2_BN128 "Experimental two-stage raw-IQ2 prefetch ring for paired BM128/BN128 prefill" OFF)
option(LIE_GLM53_IQ2_ACT_FRAGMENT_PIPELINE "Prefill-only original-IQ2 LDS fragment lookahead for full BM256/BN64 tiles" OFF)
option(LIE_GLM53_IQ2_PAIR80 "Experimental 80-token paired IQ2 expert tile" OFF)
option(LIE_GLM53_IQ2_PAIR_BN128 "Experimental 128-token paired IQ2 tile with one output tile per wave" OFF)
option(LIE_GLM53_IQ2_PAIR_BM256 "Experimental two-output-tile paired IQ2 gate/up GEMM" OFF)
option(LIE_GLM53_IQ2_PAIR_ADAPTIVE "Experimental device-side per-expert IQ2 tile selection" OFF)
option(LIE_GLM53_IQ2_HALF_MID "Prefill-only F16 paired-IQ2 output before Q2 row scaling" OFF)
option(LIE_GLM53_IQ2_SPLIT_PROJECTIONS "Prefill-only Kyojin-style separate original-IQ2 gate/up with wave-private weight staging" OFF)
option(LIE_GLM53_IQ2_PAIR_WAVE_EPILOGUE "Prefill-only original-IQ2 paired gate/up rows and SwiGLU owned by one wave" OFF)
option(LIE_GLM53_IQ2_SORTED_INPUT "Prefill-only Kyojin-style expert-sorted F16 IQ2 input in the retired expert-output buffer" OFF)
option(LIE_GLM53_Q2_DOWN_BM256 "Experimental two-output-tile Q2 down GEMM" OFF)
option(LIE_GLM53_Q2_DOWN_PACKED_PIPELINE "Experimental packed Q2 down weights with wave-private staging" OFF)
option(LIE_GLM53_Q2_DOWN_BN64_PACKED "Experimental BN64 Q2 down with the selected packed-weight pipeline" OFF)
option(LIE_GLM53_Q2_DOWN_WAVE4 "Experimental four-wave Q2 down BN64 with two output-row groups per wave" OFF)
option(LIE_GLM53_Q2_HALF_OUTPUT "Experimental F16 routed Q2 output and ordered combine" OFF)
option(LIE_GLM53_ROUTED_SKIP_PADDED_ACT "Experimental omission of unused routed activation LDS stores" OFF)
option(LIE_GLM53_ROUTED_SMALL_PREP "Compact one- to three-token routed rows in the bounds CTA" OFF)
option(LIE_GLM53_ROUTED_FAST_SWIGLU "Experimental fast exponential in routed paired SwiGLU" OFF)
option(LIE_GLM53_INDEX_WMMA "Experimental Kyojin-style matrix DSA index scorer" OFF)
option(LIE_GLM53_INDEX_WMMA_M64N128 "Experimental 64-query by 128-key original-format DSA tile" OFF)
option(LIE_GLM53_INDEX_WMMA_DIRECT_TOPK "Experimental direct selection from approximate DSA WMMA scores" OFF)
option(LIE_GLM53_INDEX_WMMA_BOUND "Conservative input-scaled F32 refinement threshold" OFF)
option(LIE_GLM53_INDEX_CANDIDATE_DIAG "Count bound-passing DSA index rows; diagnostic timing only" OFF)
option(LIE_GLM53_INDEX_REFINE_DPP "Experimental DPP row shifts in exact DSA index refinement" OFF)
set(LIE_GLM53_INDEX_REFINE_CTA_CAP 1024 CACHE STRING "Maximum CTAs per query for exact DSA index refinement (128, 256, 512 or 1024)")
set_property(CACHE LIE_GLM53_INDEX_REFINE_CTA_CAP PROPERTY STRINGS 128 256 512 1024)
option(LIE_GLM53_INDEX_KEYMAX_PARALLEL "Experimental parallel pooled-key maximum at deep context" OFF)
option(LIE_GLM53_INDEX_SCORE_TILE512 "Experimental bounded long-context DSA score backing" OFF)
option(LIE_GLM53_Q8_PLACEMENT_FIXTURE "Build original-weight Q8 placement component" OFF)
option(LIE_GLM53_INDEX_ROW4 "Experimental exact-order F32 four-row DSA prefill scorer" OFF)
option(LIE_GLM53_DECODE_INDEX_WAVE "Measured eight-wave F32 head scorer for single-token DSA decode (OFF selects scalar control)" ON)
option(LIE_GLM53_DSA_DECODE_SPLIT "Experimental split-key DSA latent decode with partial softmax combine" OFF)
option(LIE_GLM53_DSA_DECODE_PAIR_HEADS "Share F16 DSA key loads across two AR decode heads per split" OFF)
option(LIE_GLM53_DSA_VERIFY_SPLIT "Experimental split-key DSA attention for multi-query MTP verification" OFF)
option(LIE_GLM53_PV_SUM_IN_PV "Experimental sparse attention PV normalization reuse" OFF)
option(LIE_GLM53_PV_PACKED_PROBS "Experimental paired F16 sparse PV probability stores" OFF)
option(LIE_GLM53_PV_HEAD64 "Experimental shared-value sparse PV for all 64 heads" OFF)
option(LIE_GLM53_PV_LDS_DOUBLE "Experimental double-buffered sparse PV LDS staging" OFF)
option(LIE_GLM53_PV_OSPLIT2 "Experimental prefill-only split of the sparse PV output dimension" OFF)
option(LIE_GLM53_PV_4WAVE_SPLIT4 "Experimental four-wave sparse PV with four output splits and 64-head value reuse" OFF)
option(LIE_GLM53_PV_PRECOMPUTE_PROBS "Prefill-only shared F16 sparse PV probabilities for output splits" OFF)
if(LIE_GLM53_MTP AND (NOT LIE_GLM53_BATCH_PREFILL OR
   (NOT LIE_GLM53_BENCH AND NOT LIE_GLM53_INTEGRATED)))
  message(FATAL_ERROR "GLM MTP requires a core integration and the batched target path")
endif()
if(LIE_GLM53_MTP_PREDICTOR_HISTORY AND NOT LIE_GLM53_MTP)
  message(FATAL_ERROR "Predictor tail history requires GLM MTP admission")
endif()
if(LIE_GLM53_MTP_PRIME_NORMS AND NOT LIE_GLM53_MTP)
  message(FATAL_ERROR "Predictor prime norms require GLM MTP admission")
endif()
if(LIE_GLM53_MTP_VERIFY_BATCH_HEAD AND (NOT LIE_GLM53_MTP OR NOT LIE_GLM53_QWEN_MMQ))
  message(FATAL_ERROR "Batched MTP verification head requires GLM MTP and Qwen MMQ")
endif()
if(LIE_GLM53_Q8_DECODE_TRIPLE_GROUPS AND NOT LIE_GLM53_Q8_DECODE_PIPELINE)
  message(FATAL_ERROR "Q8 three-group decode requires the original-Q8 decode pipeline")
endif()
if(LIE_GLM53_Q8_DECODE_ROWS2 AND NOT LIE_GLM53_Q8_DECODE_PIPELINE)
  message(FATAL_ERROR "Q8 two-row decode requires the original-Q8 decode pipeline")
endif()
if(LIE_GLM53_Q8_DECODE_ROWS2 AND LIE_GLM53_Q8_DECODE_TRIPLE_GROUPS)
  message(FATAL_ERROR "Choose one Q8 K4096 decode experiment")
endif()
if(LIE_GLM53_Q8_DECODE_TRIPLE_LONG AND NOT LIE_GLM53_Q8_DECODE_PIPELINE)
  message(FATAL_ERROR "Q8 long-shape three-group decode requires the original-Q8 decode pipeline")
endif()
if(LIE_GLM53_BF16_GROUP8 AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "Eight-token BF16 grouping requires batched prefill")
endif()
if(LIE_GLM53_HC_FUSED_PREFILL AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "Fused mHC prefill requires explicit batched prefill")
endif()
if(LIE_GLM53_HC_FUSED_DECODE AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "Fused mHC decode requires explicit batched prefill dispatch")
endif()
if(LIE_GLM53_HC_APPLY_FUSED_PREFILL AND NOT LIE_GLM53_HC_FUSED_PREFILL)
  message(FATAL_ERROR "Attention-to-FFN mHC fusion requires fused mHC prefill")
endif()
if(LIE_GLM53_INDEX_WMMA_BOUND AND NOT LIE_GLM53_INDEX_WMMA)
  message(FATAL_ERROR "Input-scaled index refinement requires matrix scorer")
endif()
if(LIE_GLM53_INDEX_CANDIDATE_DIAG AND NOT LIE_GLM53_INDEX_WMMA_BOUND)
  message(FATAL_ERROR "Index candidate diagnosis requires bounded matrix refinement")
endif()
if(LIE_GLM53_INDEX_REFINE_DPP AND NOT LIE_GLM53_INDEX_WMMA_BOUND)
  message(FATAL_ERROR "DPP index refinement requires bounded matrix refinement")
endif()
if(NOT LIE_GLM53_INDEX_REFINE_CTA_CAP MATCHES "^(128|256|512|1024)$")
  message(FATAL_ERROR "Index refinement CTA cap must be 128, 256, 512 or 1024")
endif()
if(NOT LIE_GLM53_INDEX_REFINE_CTA_CAP STREQUAL "1024" AND NOT LIE_GLM53_INDEX_WMMA_BOUND)
  message(FATAL_ERROR "Reduced index refinement CTA cap requires bounded matrix refinement")
endif()
if(LIE_GLM53_INDEX_KEYMAX_PARALLEL AND NOT LIE_GLM53_INDEX_WMMA_BOUND)
  message(FATAL_ERROR "Parallel pooled-key maximum requires bounded matrix refinement")
endif()
if(LIE_GLM53_INDEX_SCORE_TILE512 AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "Bounded DSA score backing requires batched prefill")
endif()
if(LIE_GLM53_BATCH_FLAT_HC2_ALIAS AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "Batch flat/HC2 storage alias requires batched prefill")
endif()
if(LIE_GLM53_BATCH_STAGE_REUSE AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "Batch stage storage reuse requires batched prefill")
endif()
if(LIE_GLM53_DSA_DECODE_SPLIT AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "Split-key DSA decode requires the explicit Flash session path")
endif()
if(LIE_GLM53_DSA_DECODE_PAIR_HEADS AND NOT LIE_GLM53_DSA_DECODE_SPLIT)
  message(FATAL_ERROR "Paired DSA decode heads require split-key DSA decode")
endif()
if(LIE_GLM53_DSA_VERIFY_SPLIT AND (NOT LIE_GLM53_BATCH_PREFILL OR NOT LIE_GLM53_MTP))
  message(FATAL_ERROR "Split-key DSA verification requires batched prefill and MTP")
endif()
if(LIE_GLM53_FUSED_DECODE AND
   (NOT LIE_GLM53_QWEN_PROJECTIONS_DECODE OR NOT LIE_GLM53_GPU_SCOPES_DECODE))
  message(FATAL_ERROR "Fused decode requires Qwen decode projections and a decode GPU scope")
endif()
if(LIE_GLM53_INDEX_SCORE_TILE512 AND LIE_GLM53_INDEX_WMMA AND
   NOT LIE_GLM53_INDEX_WMMA_BOUND)
  message(FATAL_ERROR "Matrix score tiling requires bounded matrix refinement")
endif()
if(LIE_GLM53_INDEX_WMMA AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "Matrix DSA index scorer requires explicit batched prefill")
endif()
if(LIE_GLM53_INDEX_WMMA_M64N128 AND NOT LIE_GLM53_INDEX_WMMA)
  message(FATAL_ERROR "64x128 DSA matrix tile requires the matrix index scorer")
endif()
if(LIE_GLM53_INDEX_WMMA_DIRECT_TOPK AND NOT LIE_GLM53_INDEX_WMMA)
  message(FATAL_ERROR "Direct DSA top-k requires the matrix index scorer")
endif()
if(LIE_GLM53_INDEX_ROW4 AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "Four-row DSA index scorer requires explicit batched prefill")
endif()
if(LIE_GLM53_INDEX_ROW4 AND LIE_GLM53_INDEX_WMMA)
  message(FATAL_ERROR "Choose one DSA prefill index scorer experiment")
endif()
if(LIE_GLM53_ROUTER_MATRIX AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "F32 router matrix candidate requires explicit batched prefill")
endif()
if(LIE_GLM53_Q8_WIDE_F16 AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "Wide Q8 F16 candidate requires explicit batched prefill")
endif()
if(LIE_GLM53_Q8_WIDE_I8_BK4 AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "Wide Q8 I8 BK4 candidate requires explicit batched prefill")
endif()
if(LIE_GLM53_Q8_DENSE_I8_BK4 AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "Shape-selected Q8 I8 BK4 candidate requires explicit batched prefill")
endif()
if(LIE_GLM53_Q8_BK4_WAVE24 AND NOT LIE_GLM53_Q8_DENSE_I8_BK4)
  message(FATAL_ERROR "Q8 BK4 wave-ownership candidate requires exact-shape BK4 dispatch")
endif()
if(LIE_GLM53_Q8_BK4_WAVE16 AND NOT LIE_GLM53_Q8_DENSE_I8_BK4)
  message(FATAL_ERROR "Q8 BK4 sixteen-wave candidate requires exact-shape BK4 dispatch")
endif()
if(LIE_GLM53_Q8_BK4_BN256_WAVE16 AND NOT LIE_GLM53_Q8_DENSE_I8_BK4)
  message(FATAL_ERROR "Q8 BK4 BN256 candidate requires exact-shape BK4 dispatch")
endif()
if(LIE_GLM53_Q8_BK4_BN64 AND NOT LIE_GLM53_Q8_DENSE_I8_BK4)
  message(FATAL_ERROR "Q8 BK4 BN64 candidate requires exact-shape BK4 dispatch")
endif()
set(_glm53_q8_bk4_tile_count 0)
foreach(_tile IN ITEMS
    LIE_GLM53_Q8_BK4_BN64 LIE_GLM53_Q8_BK4_WAVE24
    LIE_GLM53_Q8_BK4_WAVE16 LIE_GLM53_Q8_BK4_BN256_WAVE16)
  if(${_tile})
    math(EXPR _glm53_q8_bk4_tile_count "${_glm53_q8_bk4_tile_count} + 1")
  endif()
endforeach()
if(_glm53_q8_bk4_tile_count GREATER 1)
  message(FATAL_ERROR "Choose one original-Q8 BK4 tile experiment")
endif()
if(LIE_GLM53_Q8_WIDE_I8_BK4 AND LIE_GLM53_Q8_WIDE_F16)
  message(FATAL_ERROR "Choose one wide Q8 GEMM experiment")
endif()
if(LIE_GLM53_IQ2_SCALE_REUSE AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "IQ2 scale reuse requires explicit batched prefill")
endif()
if(LIE_GLM53_IQ2_COMPACT_PREFETCH AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "IQ2 compact prefetch requires explicit batched prefill")
endif()
if(LIE_GLM53_IQ2_LDS_TABLE AND NOT LIE_GLM53_IQ2_COMPACT_PREFETCH)
  message(FATAL_ERROR "IQ2 LDS tables require compact original-IQ2 prefetch")
endif()
if(LIE_GLM53_IQ2_ARITH_SIGNS AND
   (NOT LIE_GLM53_IQ2_COMPACT_PREFETCH OR NOT LIE_GLM53_IQ2_PAIR_BN128))
  message(FATAL_ERROR "IQ2 arithmetic signs require compact prefetch and paired BN128")
endif()
if(LIE_GLM53_IQ2_PREFETCH_DEPTH2 AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "IQ2 prefetch depth 2 requires explicit batched prefill")
endif()
if(LIE_GLM53_IQ2_PREFETCH_DEPTH2 AND NOT LIE_GLM53_IQ2_COMPACT_PREFETCH)
  message(FATAL_ERROR "IQ2 prefetch depth 2 requires compact original-IQ2 loads")
endif()
if(LIE_GLM53_IQ2_PREFETCH_DEPTH2 AND NOT LIE_GLM53_IQ2_PAIR_BM256)
  message(FATAL_ERROR "IQ2 prefetch depth 2 requires paired BM256 prefill")
endif()
if(LIE_GLM53_IQ2_PREFETCH_DEPTH2_BN128 AND
   (NOT LIE_GLM53_BATCH_PREFILL OR NOT LIE_GLM53_IQ2_COMPACT_PREFETCH OR
    NOT LIE_GLM53_IQ2_PAIR_BN128))
  message(FATAL_ERROR "IQ2 BN128 prefetch depth 2 requires compact paired BN128 batched prefill")
endif()
if(LIE_GLM53_IQ2_ACT_FRAGMENT_PIPELINE AND
   (NOT LIE_GLM53_BATCH_PREFILL OR NOT LIE_GLM53_IQ2_PAIR_BM256))
  message(FATAL_ERROR "IQ2 activation fragment pipeline requires paired BM256 batched prefill")
endif()
if(LIE_GLM53_IQ2_PAIR80 AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "IQ2 paired tile 80 requires explicit batched prefill")
endif()
if(LIE_GLM53_IQ2_PAIR_BN128 AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "IQ2 paired tile 128 requires explicit batched prefill")
endif()
if(LIE_GLM53_IQ2_ACT_XOR AND
   (NOT LIE_GLM53_BATCH_PREFILL OR NOT LIE_GLM53_IQ2_PAIR_BN128))
  message(FATAL_ERROR "IQ2 activation XOR layout requires paired BN128 batched prefill")
endif()
if(LIE_GLM53_IQ2_UNIFORM_TILES AND
   (NOT LIE_GLM53_BATCH_PREFILL OR NOT LIE_GLM53_IQ2_PAIR_BN128))
  message(FATAL_ERROR "IQ2 uniform token tiles require paired BN128 batched prefill")
endif()
if(LIE_GLM53_IQ2_LIVE_TILES AND
   (NOT LIE_GLM53_BATCH_PREFILL OR NOT LIE_GLM53_IQ2_PAIR_BN128 OR
    NOT LIE_GLM53_IQ2_COMPACT_PREFETCH))
  message(FATAL_ERROR "IQ2 live-tile specialization requires compact paired BN128 batched prefill")
endif()
if(LIE_GLM53_IQ2_PAIR_BN128 AND
   (LIE_GLM53_IQ2_PAIR80 OR LIE_GLM53_IQ2_PAIR_ADAPTIVE))
  message(FATAL_ERROR "IQ2 paired tile 128 cannot share the tile 80/adaptive task encoding")
endif()
if(LIE_GLM53_IQ2_PAIR_BM256 AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "IQ2 paired BM256 requires explicit batched prefill")
endif()
if(LIE_GLM53_IQ2_HALF_MID AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "F16 paired-IQ2 middle requires explicit batched prefill")
endif()
if(LIE_GLM53_IQ2_SPLIT_PROJECTIONS AND
   (NOT LIE_GLM53_BATCH_PREFILL OR NOT LIE_GLM53_IQ2_PAIR_BN128 OR
    NOT LIE_GLM53_QWEN_MMQ))
  message(FATAL_ERROR "Split original-IQ2 prefill requires batched Qwen MMQ and BN128 routing")
endif()
if(LIE_GLM53_IQ2_PAIR_WAVE_EPILOGUE AND
   (NOT LIE_GLM53_BATCH_PREFILL OR NOT LIE_GLM53_IQ2_PAIR_BN128 OR
    NOT LIE_GLM53_QWEN_MMQ OR LIE_GLM53_IQ2_HALF_MID OR
    LIE_GLM53_IQ2_SPLIT_PROJECTIONS))
  message(FATAL_ERROR "Wave-local paired IQ2 requires BN128 prefill with F32 middle and no split projections")
endif()
if(LIE_GLM53_IQ2_SORTED_INPUT AND
   (NOT LIE_GLM53_BATCH_PREFILL OR NOT LIE_GLM53_IQ2_PAIR_BN128 OR
    NOT LIE_GLM53_QWEN_MMQ OR LIE_GLM53_IQ2_HALF_MID OR
    LIE_GLM53_IQ2_SPLIT_PROJECTIONS))
  message(FATAL_ERROR "Sorted original-IQ2 input requires BN128 prefill with F32 middle and no split projections")
endif()
if(LIE_GLM53_IQ2_PAIR_ADAPTIVE AND NOT LIE_GLM53_IQ2_PAIR80)
  message(FATAL_ERROR "Adaptive IQ2 tile selection requires BN80 kernel support")
endif()
if(LIE_GLM53_IQ2_PAIR_ADAPTIVE AND NOT LIE_GLM53_IQ2_PAIR_BM256)
  message(FATAL_ERROR "Adaptive IQ2 tile selection requires paired BM256")
endif()
# BM256 selects output rows per CTA; PAIR80 selects padded rows per expert
# task. The combined shape is admitted as an explicit composed candidate.
if(LIE_GLM53_Q2_DOWN_BM256 AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "Q2 down BM256 requires explicit batched prefill")
endif()
if(LIE_GLM53_Q2_DOWN_PACKED_PIPELINE AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "Packed Q2 down pipeline requires explicit batched prefill")
endif()
if(LIE_GLM53_Q2_DOWN_BN64_PACKED AND
   (NOT LIE_GLM53_Q2_DOWN_PACKED_PIPELINE OR LIE_GLM53_Q2_DOWN_BM256))
  message(FATAL_ERROR "BN64 Q2 down requires the packed pipeline and BM128 rows")
endif()
if(LIE_GLM53_Q2_DOWN_WAVE4 AND
   (NOT LIE_GLM53_Q2_DOWN_BN64_PACKED OR LIE_GLM53_Q2_HALF_OUTPUT))
  message(FATAL_ERROR "Four-wave Q2 down requires packed BN64 and F32 output")
endif()
if(LIE_GLM53_Q2_HALF_OUTPUT AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "Routed Q2 F16 output requires explicit batched prefill")
endif()
if(LIE_GLM53_ROUTED_SKIP_PADDED_ACT AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "Routed activation-store candidate requires explicit batched prefill")
endif()
if(LIE_GLM53_ROUTED_FAST_SWIGLU AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "Routed fast-SwiGLU candidate requires explicit batched prefill")
endif()
if(LIE_GLM53_BF16_MATRIX AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "BF16 matrix candidate requires explicit batched prefill")
endif()
if(LIE_GLM53_KYOJIN_KDA AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "Kyojin chunk KDA requires explicit batched prefill")
endif()
if(LIE_GLM53_KYOJIN_KDA_DECODE_GROUP AND
   (NOT LIE_GLM53_BATCH_PREFILL OR NOT LIE_GLM53_QWEN_PROJECTIONS_DECODE))
  message(FATAL_ERROR "Kyojin KDA decode grouping requires batched prefill and Qwen projections")
endif()
if(LIE_GLM53_KDA_QKV_DECODE_GROUP AND
   (NOT LIE_GLM53_BATCH_PREFILL OR NOT LIE_GLM53_QWEN_PROJECTIONS_DECODE))
  message(FATAL_ERROR "KDA Q/K/V decode grouping requires batched prefill and Qwen decode projections")
endif()
if(LIE_GLM53_KDA_BLOCK_INVERSE AND NOT LIE_GLM53_KYOJIN_KDA)
  message(FATAL_ERROR "Block-16 KDA inverse requires explicit Kyojin chunk KDA")
endif()
if(LIE_GLM53_KDA_FUSED_PREP AND NOT LIE_GLM53_KYOJIN_KDA)
  message(FATAL_ERROR "Fused KDA preparation requires explicit Kyojin chunk KDA")
endif()
if(LIE_GLM53_KDA_PACK_OUTPUT AND
   (NOT LIE_GLM53_KYOJIN_KDA OR NOT LIE_GLM53_QWEN_MMQ))
  message(FATAL_ERROR "Packed KDA output requires chunk KDA and Qwen Q8 projections")
endif()
if(LIE_GLM53_KDA_QKV_F16 AND
   (NOT LIE_GLM53_KYOJIN_KDA OR NOT LIE_GLM53_QWEN_MMQ OR
    NOT LIE_GLM53_Q8_DENSE_I8_BK4 OR NOT LIE_GLM53_BATCH_PREFILL))
  message(FATAL_ERROR "KDA F16 QKV requires chunk KDA, Q8 BK4 and batched prefill")
endif()
if(LIE_GLM53_Q8_RECON_HGEMM AND
   (NOT LIE_GLM53_BATCH_PREFILL OR NOT LIE_GLM53_QWEN_MMQ))
  message(FATAL_ERROR "Q8 reconstruction GEMM requires batched prefill and Qwen Q8 projections")
endif()
if(LIE_GLM53_PV_SUM_IN_PV AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "Sparse PV normalization candidate requires explicit batched prefill")
endif()
if(LIE_GLM53_PV_PACKED_PROBS AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "Sparse PV packed probability candidate requires explicit batched prefill")
endif()
if(LIE_GLM53_PV_HEAD64 AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "Sparse PV 64-head candidate requires explicit batched prefill")
endif()
if(LIE_GLM53_PV_LDS_DOUBLE AND
   (NOT LIE_GLM53_PV_HEAD64 OR NOT LIE_GLM53_PV_PACKED_PROBS))
  message(FATAL_ERROR "Sparse PV double LDS buffering requires head64 and packed probabilities")
endif()
if(LIE_GLM53_PV_PACKED_PROBS AND LIE_GLM53_PV_SUM_IN_PV)
  message(FATAL_ERROR "Choose one sparse PV probability experiment")
endif()
if(LIE_GLM53_PV_OSPLIT2 AND
   (NOT LIE_GLM53_BATCH_PREFILL OR NOT LIE_GLM53_PV_HEAD64 OR
    NOT LIE_GLM53_PV_LDS_DOUBLE OR NOT LIE_GLM53_PV_PACKED_PROBS))
  message(FATAL_ERROR "Sparse PV output split requires batched prefill, head64, double LDS and packed probabilities")
endif()
if(LIE_GLM53_PV_4WAVE_SPLIT4 AND
   (NOT LIE_GLM53_BATCH_PREFILL OR NOT LIE_GLM53_PV_HEAD64 OR
    NOT LIE_GLM53_PV_LDS_DOUBLE OR NOT LIE_GLM53_PV_PACKED_PROBS OR
    LIE_GLM53_PV_OSPLIT2 OR LIE_GLM53_PV_PRECOMPUTE_PROBS))
  message(FATAL_ERROR "Four-wave sparse PV requires 64-head packed/double prefill and excludes other output splits")
endif()
if(LIE_GLM53_PV_PRECOMPUTE_PROBS AND NOT LIE_GLM53_PV_OSPLIT2)
  message(FATAL_ERROR "Shared sparse PV probabilities require output split2")
endif()
if(LIE_GLM53_BATCH_PREFILL AND
   (NOT LIE_GLM53_QWEN_MMQ OR NOT LIE_GLM53_GPU_SCOPES_PREFILL))
  message(FATAL_ERROR "Flash batched prefill requires explicit Qwen MMQ and prefill GPU scopes")
endif()
if(LIE_GLM53_PREFILL_CHUNK4096 AND NOT LIE_GLM53_BATCH_PREFILL)
  message(FATAL_ERROR "4096-row chunks require the explicit Flash batched prefill graph")
endif()
if(LIE_SANITIZERS)
  # Host C17 instrumentation; gfx1151 device ASan is not supported. Numerical
  # GPU qualification is separate, never reported as device sanitizer coverage.
  add_compile_options("$<$<COMPILE_LANGUAGE:C>:-fsanitize=address,undefined>"
    "$<$<COMPILE_LANGUAGE:C>:-fno-omit-frame-pointer>")
  add_link_options(-fsanitize=address,undefined)
endif()
add_compile_options(-Wall -Wextra -Wpedantic -Werror -fno-common)
get_filename_component(LIE_ROOT "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
# The old entry point remains usable, but model benchmarks now build the
# canonical products. Never substitute a frozen worker or private ABI.
if(LIE_GLM53_BENCH AND NOT LIE_GLM53_INTEGRATED)
  set(LIE_GLM53_RUNTIME ON CACHE BOOL "Owned GLM53 product provider" FORCE)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_subdirectory("${LIE_ROOT}" canonical-core)
  return()
endif()
set(LIE_GLM53_PORT_ROOT "${LIE_ROOT}/.deps" CACHE PATH "Independently pinned GLM numerical source packages")
# One source owner for product, lifetime and batched-graph compositions.
# Every translation unit inherits its target's complete numerical profile.
set(lie_glm53_session_sources
  "${LIE_ROOT}/src/models/glm53/session.c"
  "${LIE_ROOT}/src/models/glm53/session_matrix.c"
  "${LIE_ROOT}/src/models/glm53/session_decode.c"
  "${LIE_ROOT}/src/models/glm53/session_prefill.c"
  "${LIE_ROOT}/src/models/glm53/session_mtp.c"
  "${LIE_ROOT}/src/models/glm53/session_open.c")
find_package(PkgConfig REQUIRED)
pkg_check_modules(PCRE2 REQUIRED IMPORTED_TARGET libpcre2-8)
include("${LIE_ROOT}/cmake/model-storage.cmake")
include("${LIE_ROOT}/cmake/byte-bpe.cmake")
include("${LIE_ROOT}/cmake/release-plan.cmake")
add_library(lie_glm53 STATIC
  "${LIE_ROOT}/src/quantized_matrix.c"
  "${LIE_ROOT}/src/models/glm53/tokenizer.c"
  "${LIE_ROOT}/src/models/glm53.c"
  "${LIE_ROOT}/src/models/glm53/qwen_mmq_layout.c"
  "${LIE_ROOT}/src/models/glm53/qwen_routed_layout.c"
  "${LIE_ROOT}/src/models/glm53/qwen_dense_layout.c"
  "${LIE_ROOT}/src/models/glm53/mha_layout.c"
  "${LIE_ROOT}/src/models/glm53/latent_prefill_layout.c"
  "${LIE_ROOT}/src/models/glm53/kda_chunk_layout.c"
  "${LIE_ROOT}/src/models/glm53/index_plan.c"
  "${LIE_ROOT}/src/models/glm53/dsa_route.c"
  "${LIE_ROOT}/src/models/glm53/ffn_route.c"
  "${LIE_ROOT}/src/models/glm53/matrix_plan.c"
  "${LIE_ROOT}/src/models/glm53/hc_plan.c"
  "${LIE_ROOT}/src/models/glm53/batch_layout.c")
target_link_libraries(lie_glm53 PUBLIC lie_release_plan)
if(TARGET lie_state)
  target_link_libraries(lie_glm53 PUBLIC lie_state)
else()
  target_sources(lie_glm53 PRIVATE "${LIE_ROOT}/src/state_layout.c")
endif()
target_include_directories(lie_glm53 PUBLIC "${LIE_ROOT}/include")
target_compile_definitions(lie_glm53 PUBLIC
  LIE_GLM53_HC_SPLIT_COLLAPSE_DECODE=$<BOOL:${LIE_GLM53_HC_SPLIT_COLLAPSE_DECODE}>
  LIE_GLM53_HC_FUSED_DECODE=$<BOOL:${LIE_GLM53_HC_FUSED_DECODE}>
  LIE_GLM53_HC_FUSED_PREFILL=$<BOOL:${LIE_GLM53_HC_FUSED_PREFILL}>
  LIE_GLM53_HC_APPLY_FUSED_PREFILL=$<BOOL:${LIE_GLM53_HC_APPLY_FUSED_PREFILL}>
  LIE_GLM53_Q8_WIDE_F16=$<BOOL:${LIE_GLM53_Q8_WIDE_F16}>
  LIE_GLM53_Q8_DENSE_I8_BK4=$<BOOL:${LIE_GLM53_Q8_DENSE_I8_BK4}>
  LIE_GLM53_IQ2_PAIR80=$<BOOL:${LIE_GLM53_IQ2_PAIR80}>
  LIE_GLM53_IQ2_PAIR_BN128=$<BOOL:${LIE_GLM53_IQ2_PAIR_BN128}>
  LIE_GLM53_Q2_DOWN_BN64_PACKED=$<BOOL:${LIE_GLM53_Q2_DOWN_BN64_PACKED}>
  LIE_GLM53_IQ2_PAIR_ADAPTIVE=$<BOOL:${LIE_GLM53_IQ2_PAIR_ADAPTIVE}>
  LIE_GLM53_INDEX_SCORE_TILE512=$<BOOL:${LIE_GLM53_INDEX_SCORE_TILE512}>
  LIE_GLM53_BATCH_FLAT_HC2_ALIAS=$<BOOL:${LIE_GLM53_BATCH_FLAT_HC2_ALIAS}>
  LIE_GLM53_BATCH_STAGE_REUSE=$<BOOL:${LIE_GLM53_BATCH_STAGE_REUSE}>
  LIE_GLM53_DSA_DECODE_SPLIT=$<BOOL:${LIE_GLM53_DSA_DECODE_SPLIT}>
  LIE_GLM53_DSA_DECODE_PAIR_HEADS=$<BOOL:${LIE_GLM53_DSA_DECODE_PAIR_HEADS}>
  LIE_GLM53_DSA_VERIFY_SPLIT=$<BOOL:${LIE_GLM53_DSA_VERIFY_SPLIT}>)
target_compile_definitions(lie_glm53 PUBLIC
  LIE_GLM53_PV_PRECOMPUTE_PROBS=$<BOOL:${LIE_GLM53_PV_PRECOMPUTE_PROBS}>)
target_link_libraries(lie_glm53 PUBLIC PkgConfig::PCRE2 lie_gguf lie_byte_bpe)
add_executable(synapse-lie-glm53-inspect "${LIE_ROOT}/tools/glm53_inspect.c")
target_link_libraries(synapse-lie-glm53-inspect PRIVATE lie_glm53)
add_executable(synapse-lie-glm53-tokenize "${LIE_ROOT}/tools/glm53_tokenize.c")
target_link_libraries(synapse-lie-glm53-tokenize PRIVATE lie_glm53)
if(LIE_GLM53_HIP)
  # Explicit architecture avoids querying a live GPU during configure/build.
  set(CMAKE_HIP_ARCHITECTURES "gfx1151" CACHE STRING "GLM numerical GPU architecture")
  enable_language(HIP)
  set(CMAKE_HIP_STANDARD 20)
  set(CMAKE_HIP_STANDARD_REQUIRED ON)
  set(glm_qwen_port "${LIE_GLM53_PORT_ROOT}/glm53-qwen-quant-kernels-v2")
  file(READ "${LIE_ROOT}/config/glm53-qwen-quant-port.json" glm_qwen_manifest)
  string(JSON glm_qwen_count LENGTH "${glm_qwen_manifest}" files)
  math(EXPR glm_qwen_last "${glm_qwen_count}-1")
  foreach(i RANGE 0 ${glm_qwen_last})
    string(JSON name MEMBER "${glm_qwen_manifest}" files ${i})
    string(JSON expected GET "${glm_qwen_manifest}" files "${name}")
    file(SHA256 "${glm_qwen_port}/${name}" actual)
    if(NOT actual STREQUAL expected)
      message(FATAL_ERROR "Selected Qwen numerical source differs: ${name}")
    endif()
  endforeach()
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(glm_quant_support_overlay "${CMAKE_CURRENT_BINARY_DIR}/generated/glm53-quant-support")
  execute_process(COMMAND "${Python3_EXECUTABLE}"
    "${LIE_ROOT}/tools/prepare-glm53-quant-support.py"
    --source "${glm_qwen_port}"
    --manifest "${LIE_ROOT}/config/glm53-qwen-quant-port.json"
    --recipe "${LIE_ROOT}/adapters/gufo-state/quantized-support-owned-edits.json"
    --support-manifest "${LIE_ROOT}/third_party/gufo/quantized-support-port.json"
    --context-recipe "${LIE_ROOT}/adapters/gufo-state/gpu-scratch-owned-edits.json"
    --output "${glm_quant_support_overlay}"
    RESULT_VARIABLE glm_quant_support_result ERROR_VARIABLE glm_quant_support_error)
  if(NOT glm_quant_support_result EQUAL 0)
    message(FATAL_ERROR "Shared GLM quantized support failed: ${glm_quant_support_error}")
  endif()
  set(glm_qwen_port "${glm_quant_support_overlay}")
  set_source_files_properties("${LIE_ROOT}/src/models/glm53/qwen_quant.hip.cpp" PROPERTIES LANGUAGE HIP)
  add_library(lie_glm53_qwen_quant STATIC "${LIE_ROOT}/src/models/glm53/qwen_quant.hip.cpp")
  set(glm_packed_dot_source "${glm_qwen_port}/vecdotq.hpp")
  set(glm_packed_dot_variant base)
  if(LIE_GLM53_IQ2_ORDERED_DECODE)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    set(glm_iq2_ordered_overlay "${CMAKE_CURRENT_BINARY_DIR}/generated/glm53-iq2-ordered")
    execute_process(COMMAND "${Python3_EXECUTABLE}"
      "${LIE_ROOT}/tools/prepare-glm53-iq2-ordered-decode.py"
      --source "${glm_qwen_port}/vecdotq.hpp"
      --manifest "${LIE_ROOT}/config/glm53-qwen-quant-port.json"
      --output "${glm_iq2_ordered_overlay}/vecdotq.hpp"
      RESULT_VARIABLE glm_iq2_ordered_result ERROR_VARIABLE glm_iq2_ordered_error)
    if(NOT glm_iq2_ordered_result EQUAL 0)
      message(FATAL_ERROR "Original-IQ2 ordered vector overlay failed: ${glm_iq2_ordered_error}")
    endif()
    target_include_directories(lie_glm53_qwen_quant SYSTEM BEFORE PRIVATE "${glm_iq2_ordered_overlay}")
    set(glm_packed_dot_source "${glm_iq2_ordered_overlay}/vecdotq.hpp")
    set(glm_packed_dot_variant ordered)
  endif()
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  # Reconfigure generated aliases when their exact recipes or bound bodies change.
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
    "${LIE_ROOT}/tools/prepare-glm53-quant-support.py"
    "${LIE_ROOT}/config/glm53-qwen-quant-port.json"
    "${LIE_ROOT}/adapters/gufo-state/quantized-support-owned-edits.json"
    "${LIE_ROOT}/third_party/gufo/quantized-support-port.json"
    "${LIE_ROOT}/adapters/gufo-state/gpu-scratch-owned-edits.json"
    "${LIE_ROOT}/tools/prepare-glm53-packed-dot-aliases.py"
    "${LIE_ROOT}/tools/prepare-glm53-quantized-dot-aliases.py"
    "${LIE_ROOT}/third_party/gufo/packed-dot-port.json"
    "${LIE_ROOT}/third_party/gufo/quantized-dot-port.json")
  set(glm_packed_dot_overlay "${CMAKE_CURRENT_BINARY_DIR}/generated/packed-dot")
  execute_process(COMMAND "${Python3_EXECUTABLE}"
    "${LIE_ROOT}/tools/prepare-glm53-packed-dot-aliases.py"
    --source "${glm_packed_dot_source}"
    --variant "${glm_packed_dot_variant}"
    --manifest "${LIE_ROOT}/third_party/gufo/packed-dot-port.json"
    --output "${glm_packed_dot_overlay}/packed-only-vecdotq.hpp"
    RESULT_VARIABLE glm_packed_dot_result ERROR_VARIABLE glm_packed_dot_error)
  if(NOT glm_packed_dot_result EQUAL 0)
    message(FATAL_ERROR "Shared packed-dot overlay failed: ${glm_packed_dot_error}")
  endif()
  execute_process(COMMAND "${Python3_EXECUTABLE}"
    "${LIE_ROOT}/tools/prepare-glm53-quantized-dot-aliases.py"
    --source "${glm_packed_dot_overlay}/packed-only-vecdotq.hpp"
    --variant "${glm_packed_dot_variant}"
    --manifest "${LIE_ROOT}/third_party/gufo/quantized-dot-port.json"
    --output "${glm_packed_dot_overlay}/vecdotq.hpp"
    RESULT_VARIABLE glm_quantized_dot_result ERROR_VARIABLE glm_quantized_dot_error)
  if(NOT glm_quantized_dot_result EQUAL 0)
    message(FATAL_ERROR "Shared quantized-dot overlay failed: ${glm_quantized_dot_error}")
  endif()
  target_include_directories(lie_glm53_qwen_quant SYSTEM BEFORE PRIVATE "${glm_packed_dot_overlay}")
  target_include_directories(lie_glm53_qwen_quant PRIVATE "${LIE_ROOT}/include" "${LIE_ROOT}/kernels/hip" "${LIE_ROOT}/adapters/hip")
  target_compile_definitions(lie_glm53_qwen_quant PRIVATE
    LIE_GLM53_Q8_DECODE_ROWS2=$<BOOL:${LIE_GLM53_Q8_DECODE_ROWS2}>
    LIE_GLM53_Q8_DECODE_TRIPLE_GROUPS=$<BOOL:${LIE_GLM53_Q8_DECODE_TRIPLE_GROUPS}>
    LIE_GLM53_Q8_DECODE_TRIPLE_LONG=$<BOOL:${LIE_GLM53_Q8_DECODE_TRIPLE_LONG}>)
  target_include_directories(lie_glm53_qwen_quant SYSTEM PRIVATE "${glm_qwen_port}" "${LIE_ROOT}/kernels/hip")
  target_compile_options(lie_glm53_qwen_quant PRIVATE -Wno-unused-function)
  if(LIE_GLM53_Q8_PLACEMENT_FIXTURE)
    set_source_files_properties("${LIE_ROOT}/tests/glm53_q8_placement_gpu.hip.cpp" PROPERTIES LANGUAGE HIP)
    add_executable(test_glm53_q8_placement_gpu
      "${LIE_ROOT}/tests/glm53_q8_placement_gpu.hip.cpp")
    target_link_libraries(test_glm53_q8_placement_gpu PRIVATE lie_glm53_qwen_quant lie_glm53)
  endif()
  set_source_files_properties("${LIE_ROOT}/src/models/glm53/gpu.hip.cpp" PROPERTIES LANGUAGE HIP)
  add_library(lie_glm53_gpu STATIC "${LIE_ROOT}/src/models/glm53/gpu.hip.cpp")
  include("${LIE_ROOT}/cmake/glm53-buffer-registry.cmake")
  target_include_directories(lie_glm53_gpu PRIVATE "${LIE_ROOT}/include")
  find_package(Threads REQUIRED)
  target_link_libraries(lie_glm53_gpu PRIVATE Threads::Threads lie_glm53_qwen_quant lie_glm53 lie_glm53_buffer_registry)
  target_compile_definitions(lie_glm53_gpu PRIVATE
    LIE_GLM53_Q8_RECON_HGEMM=$<BOOL:${LIE_GLM53_Q8_RECON_HGEMM}>
    LIE_GLM53_HC_SPLIT_COLLAPSE_DECODE=$<BOOL:${LIE_GLM53_HC_SPLIT_COLLAPSE_DECODE}>
    LIE_GLM53_HC_FUSED_DECODE=$<BOOL:${LIE_GLM53_HC_FUSED_DECODE}>
    LIE_GLM53_HC_DECODE_WIDE_WARP=$<BOOL:${LIE_GLM53_HC_DECODE_WIDE_WARP}>
    LIE_GLM53_HC_FUSED_PREFILL=$<BOOL:${LIE_GLM53_HC_FUSED_PREFILL}>
    LIE_GLM53_HC_APPLY_FUSED_PREFILL=$<BOOL:${LIE_GLM53_HC_APPLY_FUSED_PREFILL}>
    LIE_GLM53_Q8_DECODE_PIPELINE=$<BOOL:${LIE_GLM53_Q8_DECODE_PIPELINE}>
    LIE_GLM53_ROUTE_TOP8_WAVE=$<BOOL:${LIE_GLM53_ROUTE_TOP8_WAVE}>
    LIE_GLM53_ROUTE_TOP8_WAVE_DECODE=$<BOOL:${LIE_GLM53_ROUTE_TOP8_WAVE_DECODE}>
    LIE_GLM53_QWEN_MMQ=$<BOOL:${LIE_GLM53_QWEN_MMQ}>
    LIE_GLM53_BF16_GROUP8=$<BOOL:${LIE_GLM53_BF16_GROUP8}>
    LIE_GLM53_Q2_HALF_OUTPUT=$<BOOL:${LIE_GLM53_Q2_HALF_OUTPUT}>
    LIE_GLM53_INDEX_WMMA=$<BOOL:${LIE_GLM53_INDEX_WMMA}>
    LIE_GLM53_INDEX_WMMA_M64N128=$<BOOL:${LIE_GLM53_INDEX_WMMA_M64N128}>
    LIE_GLM53_INDEX_WMMA_DIRECT_TOPK=$<BOOL:${LIE_GLM53_INDEX_WMMA_DIRECT_TOPK}>
    LIE_GLM53_INDEX_WMMA_BOUND=$<BOOL:${LIE_GLM53_INDEX_WMMA_BOUND}>
    LIE_GLM53_INDEX_CANDIDATE_DIAG=$<BOOL:${LIE_GLM53_INDEX_CANDIDATE_DIAG}>
    LIE_GLM53_INDEX_REFINE_DPP=$<BOOL:${LIE_GLM53_INDEX_REFINE_DPP}>
    LIE_GLM53_INDEX_REFINE_CTA_CAP=${LIE_GLM53_INDEX_REFINE_CTA_CAP}
    LIE_GLM53_INDEX_KEYMAX_PARALLEL=$<BOOL:${LIE_GLM53_INDEX_KEYMAX_PARALLEL}>
    LIE_GLM53_INDEX_SCORE_TILE512=$<BOOL:${LIE_GLM53_INDEX_SCORE_TILE512}>
    LIE_GLM53_INDEX_ROW4=$<BOOL:${LIE_GLM53_INDEX_ROW4}>
    LIE_GLM53_DECODE_INDEX_WAVE=$<BOOL:${LIE_GLM53_DECODE_INDEX_WAVE}>
    LIE_GLM53_DSA_DECODE_SPLIT=$<BOOL:${LIE_GLM53_DSA_DECODE_SPLIT}>
    LIE_GLM53_DSA_DECODE_PAIR_HEADS=$<BOOL:${LIE_GLM53_DSA_DECODE_PAIR_HEADS}>
    LIE_GLM53_ARGMAX_WAVE_REDUCE=$<BOOL:${LIE_GLM53_ARGMAX_WAVE_REDUCE}>
    LIE_GLM53_DSA_VERIFY_SPLIT=$<BOOL:${LIE_GLM53_DSA_VERIFY_SPLIT}>)
  if(LIE_GLM53_INDEX_ROW4)
    set_source_files_properties("${LIE_ROOT}/tests/glm53_index_row4_gpu.hip.cpp" PROPERTIES LANGUAGE HIP)
    add_executable(test_glm53_index_row4_gpu
      "${LIE_ROOT}/tests/glm53_index_row4_gpu.hip.cpp")
    target_compile_definitions(test_glm53_index_row4_gpu PRIVATE LIE_GLM53_INDEX_ROW4=1)
  endif()
  if(LIE_GLM53_INDEX_WMMA)
    set_source_files_properties("${LIE_ROOT}/tests/glm53_index_wmma_gpu.hip.cpp" PROPERTIES LANGUAGE HIP)
    add_executable(test_glm53_index_wmma_gpu
      "${LIE_ROOT}/tests/glm53_index_wmma_gpu.hip.cpp")
    target_compile_definitions(test_glm53_index_wmma_gpu PRIVATE
      LIE_GLM53_INDEX_WMMA_BOUND=$<BOOL:${LIE_GLM53_INDEX_WMMA_BOUND}>
      LIE_GLM53_INDEX_CANDIDATE_DIAG=$<BOOL:${LIE_GLM53_INDEX_CANDIDATE_DIAG}>
      LIE_GLM53_INDEX_REFINE_DPP=$<BOOL:${LIE_GLM53_INDEX_REFINE_DPP}>
      LIE_GLM53_INDEX_REFINE_CTA_CAP=${LIE_GLM53_INDEX_REFINE_CTA_CAP}
      LIE_GLM53_INDEX_KEYMAX_PARALLEL=$<BOOL:${LIE_GLM53_INDEX_KEYMAX_PARALLEL}>)
  endif()
  if(LIE_GLM53_QWEN_MMQ)
    set(glm_mmq_port "${LIE_GLM53_PORT_ROOT}/glm53-qwen-mmq-kernels-v1")
    file(READ "${LIE_ROOT}/config/glm53-qwen-mmq-port.json" glm_mmq_manifest)
    string(JSON glm_mmq_count LENGTH "${glm_mmq_manifest}" files)
    math(EXPR glm_mmq_last "${glm_mmq_count}-1")
    foreach(i RANGE 0 ${glm_mmq_last})
      string(JSON name MEMBER "${glm_mmq_manifest}" files ${i})
      string(JSON expected GET "${glm_mmq_manifest}" files "${name}")
      file(SHA256 "${glm_mmq_port}/${name}" actual)
      if(NOT actual STREQUAL expected)
        message(FATAL_ERROR "Selected Qwen matrix source differs: ${name}")
      endif()
    endforeach()
    # Keep the upstream-pinned body immutable. A checked local overlay adds
    # only an F16 write-back specialization for dense Q4_K KDA Q/K.
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    set(glm_mmq_half_overlay "${CMAKE_CURRENT_BINARY_DIR}/generated/glm53-q4k-half")
    execute_process(COMMAND "${Python3_EXECUTABLE}"
      "${LIE_ROOT}/tools/prepare-glm53-q4k-kda-half.py"
      --source "${glm_mmq_port}/mmq_kernel.inc"
      --manifest "${LIE_ROOT}/config/glm53-qwen-mmq-port.json"
      --output "${glm_mmq_half_overlay}/mmq_kernel.inc"
      RESULT_VARIABLE glm_mmq_half_result ERROR_VARIABLE glm_mmq_half_error)
    if(NOT glm_mmq_half_result EQUAL 0)
      message(FATAL_ERROR "Q4_K KDA half overlay failed: ${glm_mmq_half_error}")
    endif()
    set_source_files_properties("${LIE_ROOT}/src/models/glm53/qwen_mmq.hip.cpp" PROPERTIES LANGUAGE HIP)
    add_library(lie_glm53_qwen_mmq STATIC "${LIE_ROOT}/src/models/glm53/qwen_mmq.hip.cpp")
    set(glm_fragment_overlay "${CMAKE_CURRENT_BINARY_DIR}/generated/matrix-fragments")
    file(MAKE_DIRECTORY "${glm_fragment_overlay}")
    configure_file("${LIE_ROOT}/adapters/hip/matrix-fragments-compat.hpp"
      "${glm_fragment_overlay}/mma.hpp" COPYONLY)
    target_include_directories(lie_glm53_qwen_mmq SYSTEM BEFORE PRIVATE "${glm_fragment_overlay}")
    target_include_directories(lie_glm53_qwen_mmq PRIVATE "${LIE_ROOT}/kernels/hip" "${LIE_ROOT}/adapters/hip")
    target_include_directories(lie_glm53_qwen_mmq SYSTEM BEFORE PRIVATE "${glm_mmq_half_overlay}")
    target_include_directories(lie_glm53_qwen_mmq SYSTEM BEFORE PRIVATE "${glm_packed_dot_overlay}")
    set(glm_mmq_quantizer_overlay "${CMAKE_CURRENT_BINARY_DIR}/generated/mmq-quantizer")
    execute_process(COMMAND "${Python3_EXECUTABLE}"
      "${LIE_ROOT}/tools/prepare-glm53-mmq-quantizer-aliases.py"
      --source "${glm_mmq_half_overlay}/mmq_kernel.inc" --variant q4k_half
      --manifest "${LIE_ROOT}/third_party/gufo/mmq-quantizer-port.json"
      --recipe "${LIE_ROOT}/adapters/gufo-state/mmq-quantizer-owned-edits.json"
      --output "${glm_mmq_quantizer_overlay}/mmq_kernel.inc"
      RESULT_VARIABLE glm_mmq_quantizer_result ERROR_VARIABLE glm_mmq_quantizer_error)
    if(NOT glm_mmq_quantizer_result EQUAL 0)
      message(FATAL_ERROR "Shared MMQ quantizer overlay failed: ${glm_mmq_quantizer_error}")
    endif()
    configure_file("${LIE_ROOT}/adapters/hip/mmq-quantizer-compat.inc"
      "${glm_mmq_quantizer_overlay}/quantize_mmq.inc" COPYONLY)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
      "${LIE_ROOT}/tools/prepare-glm53-mmq-matrix-aliases.py"
      "${LIE_ROOT}/third_party/gufo/mmq-matrix-port.json"
      "${LIE_ROOT}/adapters/hip/mmq-matrix-compat.inc")
    set(glm_mmq_matrix_overlay "${CMAKE_CURRENT_BINARY_DIR}/generated/mmq-matrix")
    execute_process(COMMAND "${Python3_EXECUTABLE}"
      "${LIE_ROOT}/tools/prepare-glm53-mmq-matrix-aliases.py"
      --source "${glm_mmq_quantizer_overlay}/mmq_kernel.inc"
      --manifest "${LIE_ROOT}/third_party/gufo/mmq-matrix-port.json"
      --compat "${LIE_ROOT}/adapters/hip/mmq-matrix-compat.inc"
      --output "${glm_mmq_matrix_overlay}/mmq_kernel.inc"
      RESULT_VARIABLE glm_mmq_matrix_result ERROR_VARIABLE glm_mmq_matrix_error)
    if(NOT glm_mmq_matrix_result EQUAL 0)
      message(FATAL_ERROR "Shared MMQ matrix overlay failed: ${glm_mmq_matrix_error}")
    endif()
    target_include_directories(lie_glm53_qwen_mmq SYSTEM BEFORE PRIVATE "${glm_mmq_quantizer_overlay}")
    target_include_directories(lie_glm53_qwen_mmq SYSTEM BEFORE PRIVATE "${glm_mmq_matrix_overlay}")
    target_include_directories(lie_glm53_qwen_mmq SYSTEM PRIVATE "${glm_mmq_port}" "${glm_qwen_port}" "${LIE_ROOT}/kernels/hip")
    target_compile_options(lie_glm53_qwen_mmq PRIVATE -Wno-unused-function)
    target_link_libraries(lie_glm53_qwen_mmq PRIVATE lie_glm53)
    target_link_libraries(lie_glm53_gpu PRIVATE lie_glm53_qwen_mmq)
    set(glm_routed_port "${LIE_GLM53_PORT_ROOT}/glm53-qwen-routed-kernels-v1")
    file(READ "${LIE_ROOT}/config/glm53-qwen-routed-port.json" glm_routed_manifest)
    string(JSON glm_routed_count LENGTH "${glm_routed_manifest}" files)
    math(EXPR glm_routed_last "${glm_routed_count}-1")
    foreach(i RANGE 0 ${glm_routed_last})
      string(JSON name MEMBER "${glm_routed_manifest}" files ${i})
      string(JSON expected GET "${glm_routed_manifest}" files "${name}")
      file(SHA256 "${glm_routed_port}/${name}" actual)
      if(NOT actual STREQUAL expected)
        message(FATAL_ERROR "Selected Qwen compact expert source differs: ${name}")
      endif()
    endforeach()
    set_source_files_properties("${LIE_ROOT}/src/models/glm53/qwen_routed.hip.cpp" PROPERTIES LANGUAGE HIP)
    add_library(lie_glm53_qwen_routed STATIC "${LIE_ROOT}/src/models/glm53/qwen_routed.hip.cpp")
    target_include_directories(lie_glm53_qwen_routed SYSTEM PRIVATE "${glm_routed_port}" "${glm_qwen_port}" "${LIE_ROOT}/kernels/hip")
    target_compile_options(lie_glm53_qwen_routed PRIVATE -Wno-unused-function)
    target_compile_definitions(lie_glm53_qwen_routed PRIVATE
      LIE_GLM53_IQ2_LIVE_TILES_ENABLED=$<BOOL:${LIE_GLM53_IQ2_LIVE_TILES}>
      LIE_GLM53_IQ2_SCALE_REUSE=$<BOOL:${LIE_GLM53_IQ2_SCALE_REUSE}>
      LIE_GLM53_IQ2_COMPACT_PREFETCH=$<BOOL:${LIE_GLM53_IQ2_COMPACT_PREFETCH}>
      LIE_GLM53_IQ2_LDS_TABLE=$<BOOL:${LIE_GLM53_IQ2_LDS_TABLE}>
      LIE_GLM53_IQ2_ARITH_SIGNS=$<BOOL:${LIE_GLM53_IQ2_ARITH_SIGNS}>
      LIE_GLM53_IQ2_ACT_XOR=$<BOOL:${LIE_GLM53_IQ2_ACT_XOR}>
      LIE_GLM53_IQ2_UNIFORM_TILES=$<BOOL:${LIE_GLM53_IQ2_UNIFORM_TILES}>
      LIE_GLM53_IQ2_PREFETCH_DEPTH2=$<BOOL:${LIE_GLM53_IQ2_PREFETCH_DEPTH2}>
      LIE_GLM53_IQ2_PREFETCH_DEPTH2_BN128=$<BOOL:${LIE_GLM53_IQ2_PREFETCH_DEPTH2_BN128}>
      LIE_GLM53_IQ2_ACT_FRAGMENT_PIPELINE=$<BOOL:${LIE_GLM53_IQ2_ACT_FRAGMENT_PIPELINE}>
      LIE_GLM53_IQ2_PAIR80=$<BOOL:${LIE_GLM53_IQ2_PAIR80}>
      LIE_GLM53_IQ2_PAIR_BN128=$<BOOL:${LIE_GLM53_IQ2_PAIR_BN128}>
      LIE_GLM53_IQ2_PAIR_BM256=$<BOOL:${LIE_GLM53_IQ2_PAIR_BM256}>
      LIE_GLM53_IQ2_PAIR_ADAPTIVE=$<BOOL:${LIE_GLM53_IQ2_PAIR_ADAPTIVE}>
      LIE_GLM53_IQ2_HALF_MID=$<BOOL:${LIE_GLM53_IQ2_HALF_MID}>
      LIE_GLM53_IQ2_SPLIT_PROJECTIONS=$<BOOL:${LIE_GLM53_IQ2_SPLIT_PROJECTIONS}>
      LIE_GLM53_IQ2_PAIR_WAVE_EPILOGUE=$<BOOL:${LIE_GLM53_IQ2_PAIR_WAVE_EPILOGUE}>
      LIE_GLM53_IQ2_SORTED_INPUT=$<BOOL:${LIE_GLM53_IQ2_SORTED_INPUT}>
      LIE_GLM53_Q2_DOWN_BM256=$<BOOL:${LIE_GLM53_Q2_DOWN_BM256}>
      LIE_GLM53_Q2_DOWN_PACKED_PIPELINE=$<BOOL:${LIE_GLM53_Q2_DOWN_PACKED_PIPELINE}>
      LIE_GLM53_Q2_DOWN_BN64_PACKED=$<BOOL:${LIE_GLM53_Q2_DOWN_BN64_PACKED}>
      LIE_GLM53_Q2_DOWN_WAVE4=$<BOOL:${LIE_GLM53_Q2_DOWN_WAVE4}>
      LIE_GLM53_Q2_HALF_OUTPUT=$<BOOL:${LIE_GLM53_Q2_HALF_OUTPUT}>
      LIE_GLM53_ROUTED_SKIP_PADDED_ACT=$<BOOL:${LIE_GLM53_ROUTED_SKIP_PADDED_ACT}>
      LIE_GLM53_ROUTED_SMALL_PREP=$<BOOL:${LIE_GLM53_ROUTED_SMALL_PREP}>
      LIE_GLM53_ROUTED_FAST_SWIGLU=$<BOOL:${LIE_GLM53_ROUTED_FAST_SWIGLU}>)
    target_link_libraries(lie_glm53_qwen_routed PRIVATE lie_glm53)
    target_link_libraries(lie_glm53_gpu PRIVATE lie_glm53_qwen_routed)
    if(LIE_GLM53_IQ2_LIVE_TILES)
      set_source_files_properties("${LIE_ROOT}/src/models/glm53/qwen_routed_live.hip.cpp" PROPERTIES LANGUAGE HIP)
      add_library(lie_glm53_qwen_routed_live STATIC
        "${LIE_ROOT}/src/models/glm53/qwen_routed_live.hip.cpp")
      target_include_directories(lie_glm53_qwen_routed_live SYSTEM PRIVATE
        "${glm_routed_port}" "${glm_qwen_port}" "${LIE_ROOT}/kernels/hip")
      target_compile_options(lie_glm53_qwen_routed_live PRIVATE -Wno-unused-function)
      get_target_property(_glm53_routed_defs lie_glm53_qwen_routed COMPILE_DEFINITIONS)
      target_compile_definitions(lie_glm53_qwen_routed_live PRIVATE ${_glm53_routed_defs})
      target_link_libraries(lie_glm53_qwen_routed_live PRIVATE lie_glm53)
      target_link_libraries(lie_glm53_gpu PRIVATE lie_glm53_qwen_routed_live)
    endif()
    set(glm_dense_port "${LIE_GLM53_PORT_ROOT}/glm53-qwen-dense-kernels-v1")
    file(READ "${LIE_ROOT}/config/glm53-qwen-dense-port.json" glm_dense_manifest)
    string(JSON glm_dense_count LENGTH "${glm_dense_manifest}" files)
    math(EXPR glm_dense_last "${glm_dense_count}-1")
    foreach(i RANGE 0 ${glm_dense_last})
      string(JSON name MEMBER "${glm_dense_manifest}" files ${i})
      string(JSON expected GET "${glm_dense_manifest}" files "${name}")
      file(SHA256 "${glm_dense_port}/${name}" actual)
      if(NOT actual STREQUAL expected)
        message(FATAL_ERROR "Selected Qwen dense numerical source differs: ${name}")
      endif()
    endforeach()
    set_source_files_properties("${LIE_ROOT}/src/models/glm53/qwen_dense.hip.cpp" PROPERTIES LANGUAGE HIP)
    add_library(lie_glm53_qwen_dense STATIC "${LIE_ROOT}/src/models/glm53/qwen_dense.hip.cpp")
    target_include_directories(lie_glm53_qwen_dense SYSTEM PRIVATE "${glm_dense_port}")
    target_compile_options(lie_glm53_qwen_dense PRIVATE -Wno-unused-function)
    target_compile_definitions(lie_glm53_qwen_dense PRIVATE
      LIE_GLM53_Q8_WIDE_I8_BK4=$<BOOL:${LIE_GLM53_Q8_WIDE_I8_BK4}>
      LIE_GLM53_Q8_DENSE_I8_BK4=$<BOOL:${LIE_GLM53_Q8_DENSE_I8_BK4}>
      LIE_GLM53_Q8_BK4_WAVE24=$<BOOL:${LIE_GLM53_Q8_BK4_WAVE24}>
      LIE_GLM53_Q8_BK4_WAVE16=$<BOOL:${LIE_GLM53_Q8_BK4_WAVE16}>
      LIE_GLM53_Q8_BK4_BN256_WAVE16=$<BOOL:${LIE_GLM53_Q8_BK4_BN256_WAVE16}>
      LIE_GLM53_Q8_BK4_BN64=$<BOOL:${LIE_GLM53_Q8_BK4_BN64}>
      LIE_GLM53_Q8_SHORT_ROWS=$<BOOL:${LIE_GLM53_Q8_SHORT_ROWS}>)
    target_link_libraries(lie_glm53_qwen_dense PRIVATE lie_glm53)
    target_link_libraries(lie_glm53_gpu PRIVATE lie_glm53_qwen_dense)
    if(LIE_GLM53_Q8_RECON_HGEMM)
      find_package(hipblas REQUIRED)
      set_source_files_properties("${LIE_ROOT}/src/models/glm53/q8_recon_hgemm.hip.cpp" PROPERTIES LANGUAGE HIP)
      add_library(lie_glm53_q8_recon_hgemm STATIC
        "${LIE_ROOT}/src/models/glm53/q8_recon_hgemm.hip.cpp")
      target_link_libraries(lie_glm53_q8_recon_hgemm PRIVATE lie_glm53 roc::hipblas)
      target_link_libraries(lie_glm53_gpu PRIVATE lie_glm53_q8_recon_hgemm roc::hipblas)
    endif()
    set_source_files_properties("${LIE_ROOT}/src/models/glm53/bf16_matrix.hip.cpp" PROPERTIES LANGUAGE HIP)
    add_library(lie_glm53_bf16_matrix STATIC "${LIE_ROOT}/src/models/glm53/bf16_matrix.hip.cpp")
    target_compile_options(lie_glm53_bf16_matrix PRIVATE -ffp-contract=off)
    target_link_libraries(lie_glm53_gpu PRIVATE lie_glm53_bf16_matrix)
    set_source_files_properties("${LIE_ROOT}/src/models/glm53/router_matrix.hip.cpp" PROPERTIES LANGUAGE HIP)
    add_library(lie_glm53_router_matrix STATIC "${LIE_ROOT}/src/models/glm53/router_matrix.hip.cpp")
    target_compile_options(lie_glm53_router_matrix PRIVATE -ffp-contract=off)
    target_link_libraries(lie_glm53_gpu PRIVATE lie_glm53_router_matrix)
    set(glm_mha_port "${LIE_GLM53_PORT_ROOT}/glm53-qwen-mha-kernels-v1")
    file(READ "${LIE_ROOT}/config/glm53-qwen-mha-port.json" glm_mha_manifest)
    foreach(section files adapted)
      string(JSON count LENGTH "${glm_mha_manifest}" "${section}")
      math(EXPR last "${count}-1")
      foreach(i RANGE 0 ${last})
        string(JSON name MEMBER "${glm_mha_manifest}" "${section}" ${i})
        string(JSON expected GET "${glm_mha_manifest}" "${section}" "${name}")
        if(section STREQUAL "files")
          file(SHA256 "${glm_mha_port}/${name}" actual)
        else()
          file(SHA256 "${LIE_ROOT}/src/models/glm53/${name}" actual)
        endif()
        if(NOT actual STREQUAL expected)
          message(FATAL_ERROR "Selected Qwen MHA numerical source differs: ${name}")
        endif()
      endforeach()
    endforeach()
    set_source_files_properties("${LIE_ROOT}/src/models/glm53/qwen_mha.hip.cpp" PROPERTIES LANGUAGE HIP)
    add_library(lie_glm53_qwen_mha STATIC "${LIE_ROOT}/src/models/glm53/qwen_mha.hip.cpp")
    target_include_directories(lie_glm53_qwen_mha SYSTEM PRIVATE "${glm_mha_port}")
    target_compile_options(lie_glm53_qwen_mha PRIVATE -Wno-unused-function)
    target_link_libraries(lie_glm53_qwen_mha PRIVATE lie_glm53)
    target_link_libraries(lie_glm53_gpu PRIVATE lie_glm53_qwen_mha)
    set_source_files_properties("${LIE_ROOT}/src/models/glm53/qwen_latent_prefill.hip.cpp" PROPERTIES LANGUAGE HIP)
    add_library(lie_glm53_qwen_latent STATIC "${LIE_ROOT}/src/models/glm53/qwen_latent_prefill.hip.cpp")
    target_include_directories(lie_glm53_qwen_latent SYSTEM PRIVATE "${glm_mha_port}")
    target_compile_options(lie_glm53_qwen_latent PRIVATE -Wno-unused-function)
    target_compile_definitions(lie_glm53_qwen_latent PRIVATE
      LIE_GLM53_PV_SUM_IN_PV=$<BOOL:${LIE_GLM53_PV_SUM_IN_PV}>
      LIE_GLM53_PV_PACKED_PROBS=$<BOOL:${LIE_GLM53_PV_PACKED_PROBS}>
      LIE_GLM53_PV_HEAD64=$<BOOL:${LIE_GLM53_PV_HEAD64}>
      LIE_GLM53_PV_LDS_DOUBLE=$<BOOL:${LIE_GLM53_PV_LDS_DOUBLE}>
      LIE_GLM53_PV_OSPLIT2=$<BOOL:${LIE_GLM53_PV_OSPLIT2}>
      LIE_GLM53_PV_4WAVE_SPLIT4=$<BOOL:${LIE_GLM53_PV_4WAVE_SPLIT4}>
      LIE_GLM53_PV_PRECOMPUTE_PROBS=$<BOOL:${LIE_GLM53_PV_PRECOMPUTE_PROBS}>)
    target_link_libraries(lie_glm53_qwen_latent PRIVATE lie_glm53)
    target_link_libraries(lie_glm53_gpu PRIVATE lie_glm53_qwen_latent)
    set(glm_kda_chunk_port "${LIE_GLM53_PORT_ROOT}/glm53-kda-chunk-kernels-v1")
    file(READ "${LIE_ROOT}/config/glm53-kda-chunk-port.json" glm_kda_chunk_manifest)
    string(JSON count LENGTH "${glm_kda_chunk_manifest}" files)
    math(EXPR last "${count}-1")
    foreach(i RANGE 0 ${last})
      string(JSON name MEMBER "${glm_kda_chunk_manifest}" files ${i})
      string(JSON expected GET "${glm_kda_chunk_manifest}" files "${name}")
      file(SHA256 "${glm_kda_chunk_port}/${name}" actual)
      if(NOT actual STREQUAL expected)
        message(FATAL_ERROR "Selected Kyojin KDA numerical source differs: ${name}")
      endif()
    endforeach()
    set_source_files_properties("${LIE_ROOT}/src/models/glm53/kda_chunk.hip.cpp" PROPERTIES LANGUAGE HIP)
    add_library(lie_glm53_kda_chunk STATIC "${LIE_ROOT}/src/models/glm53/kda_chunk.hip.cpp")
    target_include_directories(lie_glm53_kda_chunk SYSTEM PRIVATE "${glm_kda_chunk_port}" "${glm_dense_port}")
    target_compile_options(lie_glm53_kda_chunk PRIVATE -Wno-unused-function
      -ffp-contract=off -mllvm -disable-lsr)
    target_compile_definitions(lie_glm53_kda_chunk PRIVATE BRL=1 UNI=1 OPQ=15
      OPV=11 SB=15 ADR=1 PH1=4 PF=1
      LIE_GLM53_KDA_BLOCK_INVERSE=$<BOOL:${LIE_GLM53_KDA_BLOCK_INVERSE}>
      LIE_GLM53_KDA_FUSED_PREP=$<BOOL:${LIE_GLM53_KDA_FUSED_PREP}>)
    target_link_libraries(lie_glm53_kda_chunk PRIVATE lie_glm53)
    target_link_libraries(lie_glm53_gpu PRIVATE lie_glm53_kda_chunk)
  endif()
  add_executable(test_glm53_kda_gpu "${LIE_ROOT}/tests/glm53_kda_gpu.c")
  target_include_directories(test_glm53_kda_gpu PRIVATE "${LIE_ROOT}/include" "${LIE_ROOT}/src/models/glm53")
  target_link_libraries(test_glm53_kda_gpu PRIVATE lie_glm53_gpu m)
  add_executable(test_glm53_numeric_gpu "${LIE_ROOT}/tests/glm53_numeric_gpu.c")
  target_include_directories(test_glm53_numeric_gpu PRIVATE "${LIE_ROOT}/include" "${LIE_ROOT}/src/models/glm53")
  target_compile_definitions(test_glm53_numeric_gpu PRIVATE
    LIE_GLM53_BF16_MATRIX=$<BOOL:${LIE_GLM53_BF16_MATRIX}>)
  target_link_libraries(test_glm53_numeric_gpu PRIVATE lie_glm53_gpu m)
  add_executable(test_glm53_dsa_gpu "${LIE_ROOT}/tests/glm53_dsa_gpu.c")
  target_include_directories(test_glm53_dsa_gpu PRIVATE "${LIE_ROOT}/include" "${LIE_ROOT}/src/models/glm53")
  target_link_libraries(test_glm53_dsa_gpu PRIVATE lie_glm53_gpu m)
  add_library(lie_glm53_executor STATIC ${lie_glm53_session_sources})
  target_compile_definitions(lie_glm53_executor PUBLIC
    LIE_GLM53_MTP=$<BOOL:${LIE_GLM53_MTP}>
    LIE_GLM53_ROUTER_MATRIX=$<BOOL:${LIE_GLM53_ROUTER_MATRIX}>
    LIE_GLM53_BF16_MATRIX=$<BOOL:${LIE_GLM53_BF16_MATRIX}>
    LIE_GLM53_KYOJIN_KDA=$<BOOL:${LIE_GLM53_KYOJIN_KDA}>
    LIE_GLM53_KDA_PACK_OUTPUT=$<BOOL:${LIE_GLM53_KDA_PACK_OUTPUT}>
    LIE_GLM53_KDA_QKV_F16=$<BOOL:${LIE_GLM53_KDA_QKV_F16}>
    LIE_GLM53_Q8_RECON_HGEMM=$<BOOL:${LIE_GLM53_Q8_RECON_HGEMM}>
    LIE_GLM53_KYOJIN_KDA_DECODE_GROUP=$<BOOL:${LIE_GLM53_KYOJIN_KDA_DECODE_GROUP}>
    LIE_GLM53_KDA_QKV_DECODE_GROUP=$<BOOL:${LIE_GLM53_KDA_QKV_DECODE_GROUP}>
    LIE_GLM53_BATCH_PREFILL=$<BOOL:${LIE_GLM53_BATCH_PREFILL}>
    LIE_GLM53_PREFILL_CHUNK4096=$<BOOL:${LIE_GLM53_PREFILL_CHUNK4096}>
    LIE_GLM53_QWEN_PROJECTIONS=$<BOOL:${LIE_GLM53_QWEN_PROJECTIONS}>
    LIE_GLM53_QWEN_PROJECTIONS_PREFILL=$<BOOL:${LIE_GLM53_QWEN_PROJECTIONS_PREFILL}>
    LIE_GLM53_QWEN_PROJECTIONS_DECODE=$<BOOL:${LIE_GLM53_QWEN_PROJECTIONS_DECODE}>
    LIE_GLM53_INDEX_CANDIDATE_DIAG=$<BOOL:${LIE_GLM53_INDEX_CANDIDATE_DIAG}>
    LIE_GLM53_GPU_SCOPES=$<BOOL:${LIE_GLM53_GPU_SCOPES}>
    LIE_GLM53_GPU_SCOPES_PREFILL=$<BOOL:${LIE_GLM53_GPU_SCOPES_PREFILL}>
    LIE_GLM53_GPU_SCOPES_DECODE=$<BOOL:${LIE_GLM53_GPU_SCOPES_DECODE}>
    LIE_GLM53_FUSED_DECODE=$<BOOL:${LIE_GLM53_FUSED_DECODE}>
    LIE_GLM53_GREEDY_DECODE=$<BOOL:${LIE_GLM53_GREEDY_DECODE}>
    LIE_GLM53_MTP_PREDICTOR_HISTORY=$<BOOL:${LIE_GLM53_MTP_PREDICTOR_HISTORY}>
    LIE_GLM53_MTP_PRIME_NORMS=$<BOOL:${LIE_GLM53_MTP_PRIME_NORMS}>
    LIE_GLM53_MTP_VERIFY_BATCH_HEAD=$<BOOL:${LIE_GLM53_MTP_VERIFY_BATCH_HEAD}>)
  target_link_libraries(lie_glm53_executor PUBLIC lie_glm53 lie_glm53_gpu Threads::Threads m)
  add_executable(synapse-lie-glm53 "${LIE_ROOT}/tools/glm53_generate.c")
  target_link_libraries(synapse-lie-glm53 PRIVATE lie_glm53_executor)
  # Deliberately not a CTest entry: running requires a fresh GPU lease.
endif()
if(LIE_GLM53_BENCH AND NOT LIE_GLM53_HIP)
  message(FATAL_ERROR "The GLM benchmark provider requires explicit HIP admission")
endif()
include(CTest)
if(BUILD_TESTING)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME glm53_bf16_role_trace COMMAND "${Python3_EXECUTABLE}"
    "${LIE_ROOT}/tests/glm53_bf16_role_trace_test.py")
  add_executable(test_glm53_phase_policy "${LIE_ROOT}/tests/glm53_phase_policy.c")
  target_compile_definitions(test_glm53_phase_policy PRIVATE
    LIE_GLM53_QWEN_PROJECTIONS=$<BOOL:${LIE_GLM53_QWEN_PROJECTIONS}>
    LIE_GLM53_QWEN_PROJECTIONS_PREFILL=$<BOOL:${LIE_GLM53_QWEN_PROJECTIONS_PREFILL}>
    LIE_GLM53_QWEN_PROJECTIONS_DECODE=$<BOOL:${LIE_GLM53_QWEN_PROJECTIONS_DECODE}>
    LIE_GLM53_GPU_SCOPES=$<BOOL:${LIE_GLM53_GPU_SCOPES}>
    LIE_GLM53_GPU_SCOPES_PREFILL=$<BOOL:${LIE_GLM53_GPU_SCOPES_PREFILL}>
    LIE_GLM53_GPU_SCOPES_DECODE=$<BOOL:${LIE_GLM53_GPU_SCOPES_DECODE}>)
  add_test(NAME glm53_phase_policy COMMAND test_glm53_phase_policy)
  if(LIE_GLM53_BENCH)
    add_test(NAME glm53_quality_input_cpu COMMAND "${Python3_EXECUTABLE}"
      "${LIE_ROOT}/tests/glm53_quality_input_test.py" $<TARGET_FILE:synapse-lie-bench>)
    set_tests_properties(glm53_quality_input_cpu PROPERTIES TIMEOUT 30)
  endif()
  add_test(NAME glm53_quality_compare_cpu COMMAND "${Python3_EXECUTABLE}"
    "${LIE_ROOT}/tests/glm53_quality_compare_test.py"
    "${LIE_ROOT}/tools/analyze_glm53_quality.py")
  set_tests_properties(glm53_quality_compare_cpu PROPERTIES TIMEOUT 30)
  add_test(NAME glm53_runtime_trace_analysis COMMAND "${Python3_EXECUTABLE}"
    "${LIE_ROOT}/tests/glm53_runtime_trace_test.py")
  add_test(NAME glm53_index_depth_trace_analysis COMMAND "${Python3_EXECUTABLE}"
    "${LIE_ROOT}/tests/glm53_index_depth_trace_test.py")
  add_test(NAME glm53_live_histogram_analysis COMMAND "${Python3_EXECUTABLE}"
    "${LIE_ROOT}/tests/glm53_live_histogram_test.py"
    "${LIE_ROOT}/tools/glm53-summarize-live-histogram.py")
  find_package(Threads REQUIRED)
  # Host-only C++ shim for the private numerical wrapper; no HIP runtime or
  # model arithmetic. Production executor/core remain C17.
  enable_language(CXX)
  add_executable(test_glm53_vector_map_guard "${LIE_ROOT}/tests/glm53_vector_map_guard.cpp")
  set_target_properties(test_glm53_vector_map_guard PROPERTIES
    CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
  target_include_directories(test_glm53_vector_map_guard PRIVATE "${LIE_ROOT}/include")
  if(LIE_SANITIZERS)
    target_compile_options(test_glm53_vector_map_guard PRIVATE
      -fsanitize=address,undefined -fno-omit-frame-pointer)
  endif()
  add_test(NAME glm53_vector_map_guard COMMAND test_glm53_vector_map_guard)
  add_executable(test_glm53_mmq_layout "${LIE_ROOT}/tests/glm53_mmq_layout.c")
  target_link_libraries(test_glm53_mmq_layout PRIVATE lie_glm53)
  add_test(NAME glm53_mmq_layout COMMAND test_glm53_mmq_layout)
  add_test(NAME glm53_full_shapes COMMAND test_glm53_mmq_layout --full-shapes-only)
  add_test(NAME glm53_mmq_routed_grid COMMAND test_glm53_mmq_layout --routed-grid-only)
  add_test(NAME glm53_compact_layout COMMAND test_glm53_mmq_layout --compact-experts-only)
  add_test(NAME glm53_dense_layout COMMAND test_glm53_mmq_layout --dense-only)
  add_executable(test_glm53_mmq_prepared "${LIE_ROOT}/tests/glm53_mmq_prepared.c")
  target_link_libraries(test_glm53_mmq_prepared PRIVATE lie_glm53 m)
  add_test(NAME glm53_mmq_prepared COMMAND test_glm53_mmq_prepared)
  add_executable(test_glm53_mmq_heads "${LIE_ROOT}/tests/glm53_mmq_heads.c")
  target_link_libraries(test_glm53_mmq_heads PRIVATE lie_glm53)
  add_test(NAME glm53_mmq_heads COMMAND test_glm53_mmq_heads)
  add_executable(test_glm53_index_plan "${LIE_ROOT}/tests/glm53_index_plan.c")
  target_link_libraries(test_glm53_index_plan PRIVATE lie_glm53 m)
  add_test(NAME glm53_index_plan COMMAND test_glm53_index_plan)
  add_executable(test_glm53_dsa_route "${LIE_ROOT}/tests/glm53_dsa_route.c")
  target_link_libraries(test_glm53_dsa_route PRIVATE lie_glm53)
  add_test(NAME glm53_dsa_route COMMAND test_glm53_dsa_route)
  add_executable(test_glm53_ffn_route "${LIE_ROOT}/tests/glm53_ffn_route.c")
  target_link_libraries(test_glm53_ffn_route PRIVATE lie_glm53)
  add_test(NAME glm53_ffn_route COMMAND test_glm53_ffn_route)
  add_executable(test_glm53_matrix_plan "${LIE_ROOT}/tests/glm53_matrix_plan.c")
  target_link_libraries(test_glm53_matrix_plan PRIVATE lie_glm53)
  add_test(NAME glm53_matrix_plan COMMAND test_glm53_matrix_plan)
  add_executable(test_glm53_hc_plan "${LIE_ROOT}/tests/glm53_hc_plan.c")
  target_link_libraries(test_glm53_hc_plan PRIVATE lie_glm53)
  add_test(NAME glm53_hc_plan COMMAND test_glm53_hc_plan)
  add_executable(test_glm53_batch_layout "${LIE_ROOT}/tests/glm53_batch_layout.c")
  target_link_libraries(test_glm53_batch_layout PRIVATE lie_glm53)
  add_test(NAME glm53_batch_layout COMMAND test_glm53_batch_layout)
  add_executable(test_gguf "${LIE_ROOT}/tests/gguf.c")
  target_link_libraries(test_gguf PRIVATE lie_glm53)
  add_test(NAME glm53_gguf_parser COMMAND test_gguf)
  add_executable(test_glm53_tokenizer "${LIE_ROOT}/tests/glm53_tokenizer.c")
  target_link_libraries(test_glm53_tokenizer PRIVATE lie_glm53)
  add_test(NAME glm53_tokenizer COMMAND "${Python3_EXECUTABLE}"
    "${LIE_ROOT}/tests/glm53_tokenizer_test.py" "$<TARGET_FILE:synapse-lie-glm53-tokenize>"
    "$<TARGET_FILE:test_glm53_tokenizer>" "${CMAKE_CURRENT_BINARY_DIR}/tokenizer-fixtures")
  add_executable(test_glm53_fixture "${LIE_ROOT}/tests/glm53_fixture.c")
  target_link_libraries(test_glm53_fixture PRIVATE lie_glm53)
  add_test(NAME glm53_binding_state COMMAND "${Python3_EXECUTABLE}"
    "${LIE_ROOT}/tests/glm53_fixture_test.py" "$<TARGET_FILE:test_glm53_fixture>"
    "${CMAKE_CURRENT_BINARY_DIR}/fixtures")
  add_executable(test_glm53_session_lifetime ${lie_glm53_session_sources}
    "${LIE_ROOT}/tests/glm53_session_lifetime.c")
  set_source_files_properties("${LIE_ROOT}/tests/glm53_session_lifetime.c"
    PROPERTIES COMPILE_OPTIONS "-Wno-unused-parameter")
  target_link_libraries(test_glm53_session_lifetime PRIVATE lie_glm53 Threads::Threads m)
  target_link_options(test_glm53_session_lifetime PRIVATE -Wl,--wrap=munmap,--wrap=close)
  target_compile_definitions(test_glm53_session_lifetime PRIVATE
    LIE_GLM53_ROUTER_MATRIX=$<BOOL:${LIE_GLM53_ROUTER_MATRIX}>
    LIE_GLM53_BF16_MATRIX=$<BOOL:${LIE_GLM53_BF16_MATRIX}>
    LIE_GLM53_KYOJIN_KDA=$<BOOL:${LIE_GLM53_KYOJIN_KDA}>
    LIE_GLM53_Q8_RECON_HGEMM=$<BOOL:${LIE_GLM53_Q8_RECON_HGEMM}>
    LIE_GLM53_KDA_QKV_DECODE_GROUP=$<BOOL:${LIE_GLM53_KDA_QKV_DECODE_GROUP}>
    LIE_GLM53_BATCH_PREFILL=$<BOOL:${LIE_GLM53_BATCH_PREFILL}>
    LIE_GLM53_PREFILL_CHUNK4096=$<BOOL:${LIE_GLM53_PREFILL_CHUNK4096}>
    LIE_GLM53_QWEN_PROJECTIONS=$<BOOL:${LIE_GLM53_QWEN_PROJECTIONS}>
    LIE_GLM53_QWEN_PROJECTIONS_PREFILL=$<BOOL:${LIE_GLM53_QWEN_PROJECTIONS_PREFILL}>
    LIE_GLM53_QWEN_PROJECTIONS_DECODE=$<BOOL:${LIE_GLM53_QWEN_PROJECTIONS_DECODE}>
    LIE_GLM53_GPU_SCOPES=$<BOOL:${LIE_GLM53_GPU_SCOPES}>
    LIE_GLM53_GPU_SCOPES_PREFILL=$<BOOL:${LIE_GLM53_GPU_SCOPES_PREFILL}>
    LIE_GLM53_GPU_SCOPES_DECODE=$<BOOL:${LIE_GLM53_GPU_SCOPES_DECODE}>
    LIE_GLM53_FUSED_DECODE=$<BOOL:${LIE_GLM53_FUSED_DECODE}>
    LIE_GLM53_MTP_PREDICTOR_HISTORY=$<BOOL:${LIE_GLM53_MTP_PREDICTOR_HISTORY}>
    LIE_GLM53_MTP_PRIME_NORMS=$<BOOL:${LIE_GLM53_MTP_PRIME_NORMS}>
    LIE_GLM53_MTP_VERIFY_BATCH_HEAD=$<BOOL:${LIE_GLM53_MTP_VERIFY_BATCH_HEAD}>)
  add_test(NAME glm53_session_lifetime COMMAND "${Python3_EXECUTABLE}"
    "${LIE_ROOT}/tests/glm53_session_lifetime_test.py" "$<TARGET_FILE:test_glm53_session_lifetime>"
    "${CMAKE_CURRENT_BINARY_DIR}/session-fixtures")
  add_executable(test_glm53_executor_contract "${LIE_ROOT}/src/models/glm53/executor.c"
    "${LIE_ROOT}/src/models/glm53/capabilities.c"
    "${LIE_ROOT}/src/dispatch.c"
    "${LIE_ROOT}/src/models/glm53/batch_layout.c"
    "${LIE_ROOT}/src/models/glm53/qwen_mmq_layout.c"
    "${LIE_ROOT}/src/models/glm53/qwen_routed_layout.c"
    "${LIE_ROOT}/src/models/glm53/qwen_dense_layout.c"
    "${LIE_ROOT}/src/models/glm53/mha_layout.c"
    "${LIE_ROOT}/src/models/glm53/latent_prefill_layout.c"
    "${LIE_ROOT}/tests/glm53_executor_contract.c")
  target_include_directories(test_glm53_executor_contract PRIVATE "${LIE_ROOT}/include")
  target_link_libraries(test_glm53_executor_contract PRIVATE Threads::Threads m)
  target_link_options(test_glm53_executor_contract PRIVATE -Wl,--wrap=sigaltstack)
  target_compile_definitions(test_glm53_executor_contract PRIVATE
    LIE_GLM53_MTP=$<BOOL:${LIE_GLM53_MTP}>
    LIE_GLM53_ROUTER_MATRIX=$<BOOL:${LIE_GLM53_ROUTER_MATRIX}>
    LIE_GLM53_BF16_MATRIX=$<BOOL:${LIE_GLM53_BF16_MATRIX}>
    LIE_GLM53_KYOJIN_KDA=$<BOOL:${LIE_GLM53_KYOJIN_KDA}>
    LIE_GLM53_KDA_QKV_DECODE_GROUP=$<BOOL:${LIE_GLM53_KDA_QKV_DECODE_GROUP}>
    LIE_GLM53_Q8_WIDE_F16=$<BOOL:${LIE_GLM53_Q8_WIDE_F16}>
    LIE_GLM53_Q8_DENSE_I8_BK4=$<BOOL:${LIE_GLM53_Q8_DENSE_I8_BK4}>
    LIE_GLM53_BATCH_PREFILL=$<BOOL:${LIE_GLM53_BATCH_PREFILL}>
    LIE_GLM53_PREFILL_CHUNK4096=$<BOOL:${LIE_GLM53_PREFILL_CHUNK4096}>
    LIE_GLM53_QWEN_PROJECTIONS=$<BOOL:${LIE_GLM53_QWEN_PROJECTIONS}>
    LIE_GLM53_QWEN_PROJECTIONS_PREFILL=$<BOOL:${LIE_GLM53_QWEN_PROJECTIONS_PREFILL}>
    LIE_GLM53_QWEN_PROJECTIONS_DECODE=$<BOOL:${LIE_GLM53_QWEN_PROJECTIONS_DECODE}>
    LIE_GLM53_GREEDY_DECODE=$<BOOL:${LIE_GLM53_GREEDY_DECODE}>
    LIE_GLM53_MTP_PREDICTOR_HISTORY=$<BOOL:${LIE_GLM53_MTP_PREDICTOR_HISTORY}>
    LIE_GLM53_MTP_PRIME_NORMS=$<BOOL:${LIE_GLM53_MTP_PRIME_NORMS}>
    LIE_GLM53_MTP_VERIFY_BATCH_HEAD=$<BOOL:${LIE_GLM53_MTP_VERIFY_BATCH_HEAD}>)
  add_test(NAME glm53_executor_contract COMMAND test_glm53_executor_contract)
  # Exercise the same retained-admission/retirement code with MTP enabled on
  # CPU recording children; no model arithmetic or HIP target is involved.
  get_target_property(glm_mapping_mtp_sources test_glm53_executor_contract SOURCES)
  get_target_property(glm_mapping_mtp_defines test_glm53_executor_contract COMPILE_DEFINITIONS)
  list(FILTER glm_mapping_mtp_defines EXCLUDE REGEX "^LIE_GLM53_(MTP|BATCH_PREFILL)=")
  add_executable(test_glm53_mapping_mtp_contract ${glm_mapping_mtp_sources})
  target_include_directories(test_glm53_mapping_mtp_contract PRIVATE "${LIE_ROOT}/include")
  target_compile_definitions(test_glm53_mapping_mtp_contract PRIVATE
    ${glm_mapping_mtp_defines} LIE_GLM53_MTP=1 LIE_GLM53_BATCH_PREFILL=1)
  target_link_libraries(test_glm53_mapping_mtp_contract PRIVATE Threads::Threads m)
  target_link_options(test_glm53_mapping_mtp_contract PRIVATE -Wl,--wrap=sigaltstack)
  add_test(NAME glm53_mapping_mtp_retirement_contract COMMAND test_glm53_mapping_mtp_contract)
  unset(glm_mapping_mtp_sources)
  unset(glm_mapping_mtp_defines)
  if(TARGET lie_core)
    get_target_property(glm_contract_sources test_glm53_executor_contract SOURCES)
    list(REMOVE_ITEM glm_contract_sources "${LIE_ROOT}/tests/glm53_executor_contract.c")
    add_executable(test_glm53_core_contract ${glm_contract_sources}
      "${LIE_ROOT}/tests/glm53_core_contract.c")
    get_target_property(glm_contract_defines test_glm53_executor_contract COMPILE_DEFINITIONS)
    target_compile_definitions(test_glm53_core_contract PRIVATE ${glm_contract_defines})
    target_compile_options(test_glm53_core_contract PRIVATE -UNDEBUG)
    target_link_libraries(test_glm53_core_contract PRIVATE lie_core)
    target_link_options(test_glm53_core_contract PRIVATE -Wl,--wrap=sigaltstack)
    add_test(NAME glm53_canonical_core_contract COMMAND test_glm53_core_contract)
    set_tests_properties(glm53_canonical_core_contract PROPERTIES TIMEOUT 30)
  endif()
  if(LIE_GLM53_BATCH_PREFILL AND LIE_GLM53_MTP)
    add_test(NAME glm53_mtp_burst_trace COMMAND "${Python3_EXECUTABLE}"
      "${LIE_ROOT}/tests/glm53_mtp_burst_trace_test.py"
      "$<TARGET_FILE:test_glm53_executor_contract>")
    add_test(NAME glm53_mtp_burst_summary COMMAND "${Python3_EXECUTABLE}"
      "${LIE_ROOT}/tests/glm53_mtp_burst_summary_test.py"
      "${LIE_ROOT}/tools/glm53-summarize-mtp-bursts.py"
      "$<TARGET_FILE:test_glm53_executor_contract>")
  endif()
  set_tests_properties(glm53_gguf_parser glm53_binding_state PROPERTIES TIMEOUT 120)
  set_tests_properties(glm53_session_lifetime PROPERTIES TIMEOUT 120)
  add_executable(test_glm53_batch_graph ${lie_glm53_session_sources}
    "${LIE_ROOT}/tests/glm53_batch_graph.c")
  target_compile_options(test_glm53_batch_graph PRIVATE -Wno-unused-parameter)
  target_compile_definitions(test_glm53_batch_graph PRIVATE
    LIE_GLM53_ROUTER_MATRIX=$<BOOL:${LIE_GLM53_ROUTER_MATRIX}>
    LIE_GLM53_BF16_MATRIX=$<BOOL:${LIE_GLM53_BF16_MATRIX}>
    LIE_GLM53_KYOJIN_KDA=$<BOOL:${LIE_GLM53_KYOJIN_KDA}>
    LIE_GLM53_KDA_PACK_OUTPUT=$<BOOL:${LIE_GLM53_KDA_PACK_OUTPUT}>
    LIE_GLM53_Q8_RECON_HGEMM=$<BOOL:${LIE_GLM53_Q8_RECON_HGEMM}>
    LIE_GLM53_KDA_QKV_DECODE_GROUP=$<BOOL:${LIE_GLM53_KDA_QKV_DECODE_GROUP}>
    LIE_GLM53_INDEX_CANDIDATE_DIAG=$<BOOL:${LIE_GLM53_INDEX_CANDIDATE_DIAG}>
    LIE_GLM53_BATCH_PREFILL=1 LIE_GLM53_PREFILL_CHUNK4096=$<BOOL:${LIE_GLM53_PREFILL_CHUNK4096}>
    LIE_GLM53_QWEN_PROJECTIONS=1 LIE_GLM53_QWEN_PROJECTIONS_PREFILL=1
    LIE_GLM53_QWEN_PROJECTIONS_DECODE=1 LIE_GLM53_GPU_SCOPES=1
    LIE_GLM53_GPU_SCOPES_PREFILL=1 LIE_GLM53_GPU_SCOPES_DECODE=1
    LIE_GLM53_HC_FUSED_DECODE=$<BOOL:${LIE_GLM53_HC_FUSED_DECODE}>
    LIE_GLM53_MTP_PREDICTOR_HISTORY=$<BOOL:${LIE_GLM53_MTP_PREDICTOR_HISTORY}>
    LIE_GLM53_MTP_PRIME_NORMS=$<BOOL:${LIE_GLM53_MTP_PRIME_NORMS}>
    LIE_GLM53_MTP_VERIFY_BATCH_HEAD=$<BOOL:${LIE_GLM53_MTP_VERIFY_BATCH_HEAD}>)
  target_link_libraries(test_glm53_batch_graph PRIVATE lie_glm53 Threads::Threads m)
  target_link_options(test_glm53_batch_graph PRIVATE
    "LINKER:--wrap=lie_gguf_payload_check_identity")
  add_test(NAME glm53_batch_graph COMMAND "${Python3_EXECUTABLE}"
    "${LIE_ROOT}/tests/glm53_session_lifetime_test.py" "$<TARGET_FILE:test_glm53_batch_graph>"
    "${CMAKE_CURRENT_BINARY_DIR}/batch-graph-fixtures")
  set_tests_properties(glm53_batch_graph PROPERTIES TIMEOUT 120)
  get_property(glm_host_test_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
  foreach(glm_host_test_target IN LISTS glm_host_test_targets)
    if(glm_host_test_target MATCHES "^test_")
      target_compile_options(${glm_host_test_target} PRIVATE -UNDEBUG)
    endif()
  endforeach()
endif()
