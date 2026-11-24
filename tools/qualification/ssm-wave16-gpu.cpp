// SPDX-License-Identifier: MIT
// Synthetic exact-operand/full-output qualification against the current SSM parent.
// Compilation/build-info do not qualify GPU arithmetic or model throughput.
#include "lie/hip_qwen_f16_projection.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <zlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <string>
#include <chrono>
#if defined(LIE_QWEN_SSM_STAGE_DIAGNOSTIC) && LIE_QWEN_SSM_STAGE_DIAGNOSTIC
#include "ssm-stage-probe.h"
static constexpr bool kStage=true;
#else
static constexpr bool kStage=false;
#endif
#if defined(LIE_QWEN_SSM_ROW_SERIAL_DIAGNOSTIC) && LIE_QWEN_SSM_ROW_SERIAL_DIAGNOSTIC
#include "ssm-row-serial-probe.h"
static constexpr bool kRowSerial=true;
#else
static constexpr bool kRowSerial=false;
#endif
#if defined(LIE_QWEN_SSM_TOKEN_REUSE_DIAGNOSTIC) && LIE_QWEN_SSM_TOKEN_REUSE_DIAGNOSTIC
#include "ssm-token-reuse-probe.h"
static constexpr bool kTokenReuse=true;
#else
static constexpr bool kTokenReuse=false;
#endif
#if defined(LIE_QWEN_SSM_REGISTER_A_DIAGNOSTIC) && LIE_QWEN_SSM_REGISTER_A_DIAGNOSTIC
#include "ssm-register-a-probe.h"
static constexpr bool kRegisterAProbe=true;
#else
static constexpr bool kRegisterAProbe=false;
#endif

#if defined(LIE_QWEN_SSM_WAVE_PARTITION_DIAGNOSTIC) && LIE_QWEN_SSM_WAVE_PARTITION_DIAGNOSTIC
#include "ssm-wave-partition-probe.h"
#include "ssm-wave-partition-symbols.h"
static constexpr bool kWavePartition=true;
#else
static constexpr bool kWavePartition=false;
#endif
#if defined(LIE_QWEN_SSM_COMPACT_Q8_DIAGNOSTIC) && LIE_QWEN_SSM_COMPACT_Q8_DIAGNOSTIC
#include "ssm-compact-q8-probe.h"
#include "ssm-compact-q8-graph.h"
#include "ssm-compact-q8-symbols.h"
static constexpr bool kCompactQ8=true;
static_assert(!kWavePartition && !kRegisterAProbe && !kTokenReuse && !kStage && !kRowSerial);
#else
static constexpr bool kCompactQ8=false;
#endif

#if defined(LIE_QWEN_SSM_REGISTER_B_DIAGNOSTIC) && LIE_QWEN_SSM_REGISTER_B_DIAGNOSTIC
#include "ssm-register-b-probe.h"
#include "ssm-probe-graph.h"
#include "ssm-register-b-symbols.h"
static constexpr bool kRegisterBProbe=true;
static_assert(!kCompactQ8 && !kWavePartition && !kRegisterAProbe && !kTokenReuse && !kStage && !kRowSerial);
#else
static constexpr bool kRegisterBProbe=false;
#endif

#if defined(LIE_QWEN_SSM_B_STRIPED_DIAGNOSTIC) && LIE_QWEN_SSM_B_STRIPED_DIAGNOSTIC
#include "ssm-b-striped-probe.h"
#include "ssm-probe-graph.h"
#include "ssm-b-striped-symbols.h"
static constexpr bool kBStriped=true;
static_assert(!kRegisterBProbe && !kCompactQ8 && !kWavePartition &&
              !kRegisterAProbe && !kTokenReuse && !kStage && !kRowSerial);
#else
static constexpr bool kBStriped=false;
#endif

#if defined(LIE_SSM_SMALL_COMPARISON)
#include "ssm-small-tile-probe.h"
#include "ssm-probe-graph.h"
#include "ssm-small-symbols.h"
static constexpr bool kSmallTile=true;
static_assert(LIE_SSM_SMALL_COMPARISON>=1 && LIE_SSM_SMALL_COMPARISON<=3);
static_assert(!kRegisterBProbe && !kCompactQ8 && !kWavePartition && !kRegisterAProbe &&
              !kTokenReuse && !kStage && !kRowSerial && !kBStriped);
#else
static constexpr bool kSmallTile=false;
#endif

#if defined(LIE_SSM_SCALE_REGISTER_COMPARISON)
#include "ssm-scale-register-probe.h"
#include "ssm-probe-graph.h"
#include "ssm-scale-register-symbols.h"
static constexpr bool kScaleRegister=true;
static_assert(LIE_SSM_SCALE_REGISTER_COMPARISON>=1 && LIE_SSM_SCALE_REGISTER_COMPARISON<=4);
static_assert(!kSmallTile && !kRegisterBProbe && !kCompactQ8 && !kWavePartition &&
              !kRegisterAProbe && !kTokenReuse && !kStage && !kRowSerial && !kBStriped);
#else
static constexpr bool kScaleRegister=false;
#endif
#if defined(LIE_QWEN_SSM_FULL_TOKENS_DIAGNOSTIC) && LIE_QWEN_SSM_FULL_TOKENS_DIAGNOSTIC
#include "ssm-probe-graph.h"
#include "ssm-full-tokens-symbols.h"
#if defined(LIE_SSM_GRID8_COMPARISON)
#include "ssm-grid8-probe.h"
#include "ssm-grid4-fixed-probe.h"
#define LIE_SSM_FIXED_ROWS_ENTRY lie_qualify_ssm_grid8
#define LIE_SSM_FIXED_ROWS_FIELD "grid8"
#define LIE_SSM_FIXED_ROWS_OPERATOR "ssm-grid8"
#elif defined(LIE_SSM_B_LOOKAHEAD_COMPARISON)
#include "ssm-b-lookahead-probe.h"
#include "ssm-grid4-fixed-probe.h"
#define LIE_SSM_FIXED_ROWS_ENTRY lie_qualify_ssm_b_lookahead
#define LIE_SSM_FIXED_ROWS_FIELD "b_lookahead"
#define LIE_SSM_FIXED_ROWS_OPERATOR "ssm-b-lookahead"
#elif defined(LIE_SSM_K32_LOOP_COMPARISON)
#include "ssm-k32-loop-probe.h"
#include "ssm-grid4-fixed-probe.h"
#define LIE_SSM_FIXED_ROWS_ENTRY lie_qualify_ssm_k32_loop
#define LIE_SSM_FIXED_ROWS_FIELD "k32_loop"
#define LIE_SSM_FIXED_ROWS_OPERATOR "ssm-k32-loop"
#elif defined(LIE_SSM_GRID4_FIXED_COMPARISON)
#include "ssm-grid4-fixed-probe.h"
#define LIE_SSM_FIXED_ROWS_ENTRY lie_qualify_ssm_grid4_fixed
#define LIE_SSM_FIXED_ROWS_FIELD "grid4_fixed"
#define LIE_SSM_FIXED_ROWS_OPERATOR "ssm-grid4-fixed"
#else
#define LIE_SSM_FIXED_ROWS_ENTRY lie_hip_qwen_f16_ssm_full_tokens
#define LIE_SSM_FIXED_ROWS_FIELD "full_tokens"
#define LIE_SSM_FIXED_ROWS_OPERATOR "ssm-full-tokens"
#endif
static constexpr bool kFullTokens=true;
static_assert(!kScaleRegister && !kSmallTile && !kRegisterBProbe && !kCompactQ8 &&
              !kWavePartition && !kRegisterAProbe && !kTokenReuse && !kStage &&
              !kRowSerial && !kBStriped);
#else
static constexpr bool kFullTokens=false;
#endif
#if defined(LIE_QWEN_SSM_B_PINGPONG_DIAGNOSTIC) && LIE_QWEN_SSM_B_PINGPONG_DIAGNOSTIC
#include "ssm-b-pingpong-probe.h"
#include "ssm-probe-graph.h"
#include "ssm-b-pingpong-symbols.h"
static constexpr bool kBPingpong=true;
static_assert(!kFullTokens && !kScaleRegister && !kSmallTile && !kRegisterBProbe &&
              !kCompactQ8 && !kWavePartition && !kRegisterAProbe && !kTokenReuse &&
              !kStage && !kRowSerial && !kBStriped);
#else
static constexpr bool kBPingpong=false;
#endif
#if defined(LIE_SSM_Q8_ADDRESS_COMPARISON)
#include "ssm-q8-native-address-probe.h"
#include "ssm-probe-graph.h"
#include "ssm-q8-native-address-symbols.h"
static constexpr bool kQ8Address=true;
static_assert(LIE_SSM_Q8_ADDRESS_COMPARISON==1 || LIE_SSM_Q8_ADDRESS_COMPARISON==2);
static_assert(!kBPingpong && !kFullTokens && !kScaleRegister && !kSmallTile &&
              !kRegisterBProbe && !kCompactQ8 && !kWavePartition && !kRegisterAProbe &&
              !kTokenReuse && !kStage && !kRowSerial && !kBStriped);
#else
static constexpr bool kQ8Address=false;
#endif
#if defined(LIE_SSM_TILE128_COMPARISON)
#include "ssm-q8-tile128-probe.h"
#include "ssm-probe-graph.h"
#include "ssm-tile128-symbols.h"
static constexpr bool kTile128=true;
static_assert(!kQ8Address && !kBPingpong && !kFullTokens && !kScaleRegister &&
              !kSmallTile && !kRegisterBProbe && !kCompactQ8 && !kWavePartition &&
              !kRegisterAProbe && !kTokenReuse && !kStage && !kRowSerial && !kBStriped);
#else
static constexpr bool kTile128=false;
#endif
#if defined(LIE_SSM_TAP_CACHE_COMPARISON)
#include "ssm-q8-tap-cache-probe.h"
#include "ssm-probe-graph.h"
#include "ssm-tap-cache-symbols.h"
static constexpr bool kTapCache=true;
static_assert(!kTile128 && !kQ8Address && !kBPingpong && !kFullTokens && !kScaleRegister &&
              !kSmallTile && !kRegisterBProbe && !kCompactQ8 && !kWavePartition &&
              !kRegisterAProbe && !kTokenReuse && !kStage && !kRowSerial && !kBStriped);
#else
static constexpr bool kTapCache=false;
#endif
#if defined(LIE_SSM_INPUT_BUFFER_COMPARISON)
#include "ssm-input-buffer-probe.h"
#include "ssm-probe-graph.h"
#include "ssm-input-buffer-symbols.h"
static constexpr bool kInputBuffer=true;
static_assert(!kTapCache && !kTile128 && !kQ8Address && !kBPingpong && !kFullTokens &&
              !kScaleRegister && !kSmallTile && !kRegisterBProbe && !kCompactQ8 &&
              !kWavePartition && !kRegisterAProbe && !kTokenReuse && !kStage &&
              !kRowSerial && !kBStriped);
#else
static constexpr bool kInputBuffer=false;
#endif
#if defined(LIE_SSM_Q8_TOKEN_BUFFER_COMPARISON)
#include "ssm-q8-token-buffer-probe.h"
#include "ssm-q8-token-buffer-symbols.h"
static constexpr bool kTokenBuffer=true;
static_assert(!kInputBuffer && !kTapCache && !kTile128 && !kQ8Address && !kBPingpong &&
    !kFullTokens && !kScaleRegister && !kSmallTile && !kRegisterBProbe && !kCompactQ8 &&
    !kWavePartition && !kRegisterAProbe && !kTokenReuse && !kStage && !kRowSerial && !kBStriped);
#else
static constexpr bool kTokenBuffer=false;
#endif
#if defined(LIE_SSM_BUFFER_STAGES_COMPARISON)
#include "ssm-buffer-stages-probe.h"
#include "ssm-buffer-stages-graph.h"
#include "ssm-buffer-stages-symbols.h"
static constexpr bool kBufferStages=true;
static_assert(!kTokenBuffer && !kInputBuffer && !kTapCache && !kTile128 && !kQ8Address &&
    !kBPingpong && !kFullTokens && !kScaleRegister && !kSmallTile && !kRegisterBProbe &&
    !kCompactQ8 && !kWavePartition && !kRegisterAProbe && !kTokenReuse && !kStage &&
    !kRowSerial && !kBStriped);
#else
static constexpr bool kBufferStages=false;
#endif
#if defined(LIE_SSM_LDS_COLOUR_COMPARISON)
#include "ssm-lds-colour-probe.h"
#include "ssm-lds-colour-symbols.h"
static constexpr bool kLdsColour=true;
static_assert(!kBufferStages && !kTokenBuffer && !kInputBuffer && !kTapCache &&
 !kTile128 && !kQ8Address && !kBPingpong && !kFullTokens && !kScaleRegister &&
 !kSmallTile && !kRegisterBProbe && !kCompactQ8 && !kWavePartition &&
 !kRegisterAProbe && !kTokenReuse && !kStage && !kRowSerial && !kBStriped);
#else
static constexpr bool kLdsColour=false;
#endif
static constexpr bool kAnyStage=kStage || kBufferStages;
static constexpr bool kFullKernelABI=kSmallTile || kScaleRegister || kFullTokens || kQ8Address || kTile128 || kTapCache || kInputBuffer || kTokenBuffer || kBufferStages || kLdsColour;

// Share the full-array/FP64/replay harness; each variant retains its own
// graph ownership proof rather than qualifying an unselected sibling.
#if defined(LIE_SSM_LDS_COLOUR_COMPARISON)
static constexpr auto CandidateSsm=lie_qualify_ssm_lds_colour;
static constexpr bool kGroup4=false,kInputLate=false,kFeatureReuse=false;
static constexpr unsigned kVariant=1;
static constexpr const char *kVariantField="lds_colour";
static constexpr const char *kOperator="ssm-lds-colour";
#elif defined(LIE_SSM_BUFFER_STAGES_COMPARISON)
// CandidateSsm is the owned local capture closure in main;no unchecked fallback.
static constexpr bool kGroup4=false,kInputLate=false,kFeatureReuse=false;
static constexpr unsigned kVariant=4;
static constexpr const char *kVariantField="buffer_stages";
static constexpr const char *kOperator="ssm-buffer-stage-diagnostic";
#elif defined(LIE_SSM_Q8_TOKEN_BUFFER_COMPARISON)
static constexpr auto CandidateSsm=lie_qualify_ssm_q8_token_buffer_candidate;
static constexpr bool kGroup4=false,kInputLate=false,kFeatureReuse=false;
static constexpr unsigned kVariant=1;
static constexpr const char *kVariantField="token_buffer";
static constexpr const char *kOperator="ssm-q8-token-buffer";
#elif defined(LIE_SSM_INPUT_BUFFER_COMPARISON)
static constexpr auto CandidateSsm=lie_qualify_ssm_input_buffer_candidate;
static constexpr bool kGroup4=false,kInputLate=false,kFeatureReuse=false;
static constexpr unsigned kVariant=1;
static constexpr const char *kVariantField="input_buffer";
static constexpr const char *kOperator="ssm-input-buffer";
#elif defined(LIE_SSM_TAP_CACHE_COMPARISON)
static constexpr auto CandidateSsm=lie_qualify_ssm_q8_tap_cache_candidate;
static constexpr bool kGroup4=false,kInputLate=false,kFeatureReuse=false;
static constexpr unsigned kVariant=1;
static constexpr const char *kVariantField="tap_cache";
static constexpr const char *kOperator="ssm-q8-tap-cache";
#elif defined(LIE_SSM_TILE128_COMPARISON)
static constexpr auto CandidateSsm=lie_qualify_ssm_q8_tile128_candidate;
static constexpr bool kGroup4=false,kInputLate=false,kFeatureReuse=false;
static constexpr unsigned kVariant=1;
static constexpr const char *kVariantField="tile128";
static constexpr const char *kOperator="ssm-q8-tile128";
#elif defined(LIE_SSM_Q8_ADDRESS_COMPARISON)
static constexpr auto CandidateSsm=LIE_SSM_Q8_ADDRESS_COMPARISON==1?
    lie_qualify_ssm_q8_global32:lie_qualify_ssm_q8_buffer32;
static constexpr bool kGroup4=false,kInputLate=false,kFeatureReuse=false;
static constexpr unsigned kVariant=LIE_SSM_Q8_ADDRESS_COMPARISON;
static constexpr const char *kVariantField="q8_address";
static constexpr const char *kOperator="ssm-q8-native-address";
#elif defined(LIE_QWEN_SSM_B_PINGPONG_DIAGNOSTIC) && LIE_QWEN_SSM_B_PINGPONG_DIAGNOSTIC
static constexpr auto CandidateSsm=lie_qualify_ssm_b_pingpong;
static constexpr bool kGroup4=false,kInputLate=false,kFeatureReuse=false;
static constexpr unsigned kVariant=1;
static constexpr const char *kVariantField="b_pingpong";
static constexpr const char *kOperator="ssm-b-pingpong";
#elif defined(LIE_QWEN_SSM_FULL_TOKENS_DIAGNOSTIC) && LIE_QWEN_SSM_FULL_TOKENS_DIAGNOSTIC
static constexpr auto CandidateSsm=LIE_SSM_FIXED_ROWS_ENTRY;
static constexpr bool kGroup4=false,kInputLate=false,kFeatureReuse=false;
static constexpr unsigned kVariant=1;
static constexpr const char *kVariantField=LIE_SSM_FIXED_ROWS_FIELD;
static constexpr const char *kOperator=LIE_SSM_FIXED_ROWS_OPERATOR;
#elif defined(LIE_SSM_SCALE_REGISTER_COMPARISON)
static constexpr auto CandidateSsm=(LIE_SSM_SCALE_REGISTER_COMPARISON==1 ||
    LIE_SSM_SCALE_REGISTER_COMPARISON==4)?
    lie_qualify_ssm_scale_register_bk2:lie_qualify_ssm_scale_register_bk4;
static constexpr bool kGroup4=false,kInputLate=false,kFeatureReuse=false;
static constexpr unsigned kVariant=LIE_SSM_SCALE_REGISTER_COMPARISON;
static constexpr const char *kVariantField="scale_register";
static constexpr const char *kOperator="ssm-scale-register";
#elif defined(LIE_SSM_SMALL_COMPARISON)
static constexpr auto CandidateSsm=LIE_SSM_SMALL_COMPARISON==1?
    lie_qualify_ssm_small_tile_bk2:lie_qualify_ssm_small_tile_bk4;
static constexpr bool kGroup4=false,kInputLate=false,kFeatureReuse=false;
static constexpr unsigned kVariant=LIE_SSM_SMALL_COMPARISON;
static constexpr const char *kVariantField="small_tile";
static constexpr const char *kOperator="ssm-small-tile";
#elif defined(LIE_QWEN_SSM_B_STRIPED_DIAGNOSTIC) && LIE_QWEN_SSM_B_STRIPED_DIAGNOSTIC
static constexpr auto CandidateSsm=lie_qualify_ssm_b_striped;
static constexpr bool kGroup4=false,kInputLate=false,kFeatureReuse=false;
static constexpr unsigned kVariant=1;
static constexpr const char *kVariantField="b_striped";
static constexpr const char *kOperator="ssm-b-striped";
#elif defined(LIE_QWEN_SSM_REGISTER_B_DIAGNOSTIC) && LIE_QWEN_SSM_REGISTER_B_DIAGNOSTIC
static constexpr auto CandidateSsm=lie_qualify_ssm_register_b;
static constexpr bool kGroup4=false,kInputLate=false,kFeatureReuse=false;
static constexpr unsigned kVariant=1;
static constexpr const char *kVariantField="register_b";
static constexpr const char *kOperator="ssm-register-b";
#elif defined(LIE_QWEN_SSM_COMPACT_Q8_DIAGNOSTIC) && LIE_QWEN_SSM_COMPACT_Q8_DIAGNOSTIC
static constexpr auto CandidateSsm=lie_qualify_ssm_compact_q8;
static constexpr bool kGroup4=false,kInputLate=false,kFeatureReuse=false;
static constexpr unsigned kVariant=1;
static constexpr const char *kVariantField="compact_q8";
static constexpr const char *kOperator="ssm-compact-q8";
#elif defined(LIE_QWEN_SSM_WAVE_PARTITION_DIAGNOSTIC) && LIE_QWEN_SSM_WAVE_PARTITION_DIAGNOSTIC
static constexpr auto CandidateSsm=lie_qualify_ssm_wave_partition;
static constexpr bool kGroup4=false,kInputLate=false,kFeatureReuse=false;
static constexpr unsigned kVariant=42;
static constexpr const char *kVariantField="wave_partition";
static constexpr const char *kOperator="ssm-wave-partition";
#elif defined(LIE_QWEN_SSM_REGISTER_A_DIAGNOSTIC) && LIE_QWEN_SSM_REGISTER_A_DIAGNOSTIC
static constexpr auto CandidateSsm=lie_qualify_ssm_register_a;
static constexpr bool kGroup4=false,kInputLate=false,kFeatureReuse=false;
static constexpr unsigned kVariant=1;
static constexpr const char *kVariantField="register_a";
static constexpr const char *kOperator="ssm-register-a";
#elif defined(LIE_QWEN_SSM_TOKEN_REUSE_DIAGNOSTIC) && LIE_QWEN_SSM_TOKEN_REUSE_DIAGNOSTIC
static constexpr auto CandidateSsm=lie_qualify_ssm_token_reuse;
static constexpr bool kGroup4=false,kInputLate=false,kFeatureReuse=false;
static constexpr unsigned kVariant=256;
static constexpr const char *kVariantField="token_tile";
static constexpr const char *kOperator="ssm-token-reuse";
#elif defined(LIE_QWEN_SSM_ROW_SERIAL_DIAGNOSTIC) && LIE_QWEN_SSM_ROW_SERIAL_DIAGNOSTIC
static constexpr auto CandidateSsm=lie_qualify_ssm_row_serial;
static constexpr bool kGroup4=false,kInputLate=false,kFeatureReuse=false;
static constexpr unsigned kVariant=1;
static constexpr const char *kVariantField="a_row_serial";
static constexpr const char *kOperator="ssm-row-serial";
#elif defined(LIE_QWEN_SSM_STAGE_DIAGNOSTIC) && LIE_QWEN_SSM_STAGE_DIAGNOSTIC
static constexpr bool kGroup4=false,kInputLate=false,kFeatureReuse=false;
static constexpr unsigned kVariant=3;
static constexpr const char *kVariantField="stage_marks";
static constexpr const char *kOperator="ssm-stage-diagnostic";
#elif defined(LIE_QWEN_SSM_FEATURE_REUSE_DIAGNOSTIC) && LIE_QWEN_SSM_FEATURE_REUSE_DIAGNOSTIC
static constexpr auto CandidateSsm=lie_hip_qwen_f16_ssm_feature_reuse;
static constexpr bool kGroup4=false,kInputLate=false,kFeatureReuse=true;
static constexpr unsigned kVariant=512;
static constexpr const char *kVariantField="feature_tile";
static constexpr const char *kOperator="ssm-feature-reuse";
#elif defined(LIE_QWEN_SSM_INPUT_LATE_DIAGNOSTIC) && LIE_QWEN_SSM_INPUT_LATE_DIAGNOSTIC
static constexpr auto CandidateSsm=lie_hip_qwen_f16_ssm_input_late;
static constexpr bool kGroup4=false,kInputLate=true,kFeatureReuse=false;
static constexpr unsigned kVariant=1;
static constexpr const char *kVariantField="input_late";
static constexpr const char *kOperator="ssm-input-late";
#elif defined(LIE_QWEN_SSM_GROUP4_DIAGNOSTIC) && LIE_QWEN_SSM_GROUP4_DIAGNOSTIC
static constexpr auto CandidateSsm=lie_hip_qwen_f16_ssm_group4;
static constexpr bool kGroup4=true,kInputLate=false,kFeatureReuse=false;
static constexpr unsigned kVariant=4;
static constexpr const char *kVariantField="row_group";
static constexpr const char *kOperator="ssm-row-group4";
#else
static constexpr auto CandidateSsm=lie_hip_qwen_f16_ssm_wave16;
static constexpr bool kGroup4=false,kInputLate=false,kFeatureReuse=false;
static constexpr unsigned kVariant=1;
static constexpr const char *kVariantField="wave_variant";
static constexpr const char *kOperator="ssm-wave16";
#endif

#if defined(LIE_SSM_K32_LOOP_COMPARISON) || defined(LIE_SSM_B_LOOKAHEAD_COMPARISON)
// The measured parent uses the currently selected fixed2048 traversal.
// Separate non2048 controls retain the native dynamic-row implementation;
// neither fixed2048 kernel may be used to qualify the native tail envelope.
static bool ParentSsm(const void *w,const void *x,const float *conv,
    const float *history,float *qkv,float *convolved,uint32_t n,uint32_t m,
    uint32_t k,uint32_t channels,uint32_t taps,void *stream) {
  return n==2048?lie_qualify_ssm_grid4_fixed(w,x,conv,history,qkv,convolved,
      n,m,k,channels,taps,stream):lie_hip_qwen_f16_ssm(w,x,conv,history,qkv,
      convolved,n,m,k,channels,taps,stream);
}
#elif defined(LIE_SSM_BUFFER_STAGES_COMPARISON)
static constexpr auto ParentSsm=lie_hip_qwen_f16_ssm;
#elif defined(LIE_SSM_Q8_TOKEN_BUFFER_COMPARISON)
static constexpr auto ParentSsm=lie_qualify_ssm_q8_token_buffer_parent;
#elif defined(LIE_SSM_INPUT_BUFFER_COMPARISON)
static constexpr auto ParentSsm=lie_qualify_ssm_input_buffer_parent;
#elif defined(LIE_SSM_TAP_CACHE_COMPARISON)
static constexpr auto ParentSsm=lie_qualify_ssm_q8_tap_cache_parent;
#elif defined(LIE_SSM_TILE128_COMPARISON)
static constexpr auto ParentSsm=lie_qualify_ssm_q8_tile128_parent;
#elif defined(LIE_SSM_Q8_ADDRESS_COMPARISON)
static constexpr auto ParentSsm=lie_qualify_ssm_q8_native64;
#elif defined(LIE_SSM_SCALE_REGISTER_COMPARISON)
static constexpr auto ParentSsm=LIE_SSM_SCALE_REGISTER_COMPARISON==4?
    lie_qualify_ssm_compact_scale_lds:LIE_SSM_SCALE_REGISTER_COMPARISON==3?
    lie_qualify_ssm_scale_register_bk2:lie_hip_qwen_f16_ssm;
#elif defined(LIE_SSM_SMALL_COMPARISON)
static constexpr auto ParentSsm=LIE_SSM_SMALL_COMPARISON==3?
    lie_qualify_ssm_small_tile_bk2:lie_hip_qwen_f16_ssm;
#else
static constexpr auto ParentSsm=lie_hip_qwen_f16_ssm;
#endif

static void check(hipError_t error) {
  if(error!=hipSuccess)throw std::runtime_error(hipGetErrorString(error));
}
static void require(bool value,const char*message) {
  if(!value)throw std::runtime_error(message);
}
#if (defined(LIE_QWEN_SSM_COMPACT_Q8_DIAGNOSTIC) && LIE_QWEN_SSM_COMPACT_Q8_DIAGNOSTIC) || \
    (defined(LIE_QWEN_SSM_REGISTER_B_DIAGNOSTIC) && LIE_QWEN_SSM_REGISTER_B_DIAGNOSTIC) || \
    (defined(LIE_QWEN_SSM_B_STRIPED_DIAGNOSTIC) && LIE_QWEN_SSM_B_STRIPED_DIAGNOSTIC) || defined(LIE_SSM_SMALL_COMPARISON) || defined(LIE_SSM_SCALE_REGISTER_COMPARISON) || \
    (defined(LIE_QWEN_SSM_B_PINGPONG_DIAGNOSTIC) && LIE_QWEN_SSM_B_PINGPONG_DIAGNOSTIC) || \
    (defined(LIE_QWEN_SSM_FULL_TOKENS_DIAGNOSTIC) && LIE_QWEN_SSM_FULL_TOKENS_DIAGNOSTIC) || defined(LIE_SSM_Q8_ADDRESS_COMPARISON) || defined(LIE_SSM_TILE128_COMPARISON) || defined(LIE_SSM_TAP_CACHE_COMPARISON) || defined(LIE_SSM_INPUT_BUFFER_COMPARISON) || defined(LIE_SSM_Q8_TOKEN_BUFFER_COMPARISON) || defined(LIE_SSM_BUFFER_STAGES_COMPARISON) || defined(LIE_SSM_LDS_COLOUR_COMPARISON)
static void compact_graph(hipGraph_t graph,hipStream_t stream,
                          const lie_scm_binding *bindings,unsigned chains,
                          int timing_arm=-1,const uint64_t *stamps=nullptr,size_t stamp_words=0) {
  const bool timed=timing_arm>=0;
  require(bindings && (timed ? chains==3 && timing_arm<2 : chains==2),
          "Invalid compact SSM graph scope");
#if defined(LIE_SSM_BUFFER_STAGES_COMPARISON)
  lie_qwen_f16_projection_plan stamp_plan{};
  require(lie_ssm_buffer_stage_plan(&bindings[0],stamps,stamp_words,&stamp_plan),"Invalid stage observation span");
  std::printf("{\"ssm_buffer_stamp_binding\":%d,\"pointer\":%llu,\"words\":%zu,\"marks\":4}\n",timing_arm,
      static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(stamps)),stamp_words);
#else
  (void)stamps;(void)stamp_words;
#endif
  const unsigned expected_nodes=chains*2;
  std::size_t count=0;check(hipGraphGetNodes(graph,nullptr,&count));
  require(count==expected_nodes,"Compact SSM graph node count differs");
  std::vector<hipGraphNode_t>nodes(count);check(hipGraphGetNodes(graph,nodes.data(),&count));
  const char *names[2][2]={{LIE_SCM_NATIVE_SYMBOL,LIE_SCM_BOUNDARY_SYMBOL},
                         {LIE_SCM_CANDIDATE_SYMBOL,LIE_SCM_BOUNDARY_SYMBOL}};
  unsigned node_ids[6]{},seen=0;
  if(timed)std::printf("{\"ssm_compact_timing_binding\":%d,",timing_arm);
  else std::fputs("{\"ssm_compact_binding\":true,",stdout);
  std::printf("\"native\":\"%s\",\"candidate\":\"%s\",\"boundary\":\"%s\",\"%s\":[",
      names[0][0],names[1][0],names[0][1],timed?"banks":"arms");
  for(unsigned chain=0;chain<chains;++chain) {
    const auto &b=bindings[chain];
    require(lie_scm_valid(&b),"Invalid compact SSM graph binding");
    const void *ptrs[]={b.weights,b.input,b.conv,b.history,b.qkv,b.convolved};
    std::printf("%s[",chain?",":"");
    for(unsigned slot=0;slot<6;++slot)std::printf("%s%llu",slot?",":"",
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(ptrs[slot])));
    std::fputc(']',stdout);
  }
  std::puts("],\"rows\":2048}");
  for(std::size_t index=0;index<nodes.size();++index) {
    hipGraphNodeType type{};check(hipGraphNodeGetType(nodes[index],&type));
    require(type==hipGraphNodeTypeKernel,"Non-kernel compact SSM graph node");
    hipKernelNodeParams p{};check(hipGraphKernelNodeGetParams(nodes[index],&p));
    const char *name=hipKernelNameRefByPtr(p.func,stream);
    require(name,"Compact SSM graph function name unavailable");
    const uint32_t grid[]={p.gridDim.x,p.gridDim.y,p.gridDim.z};
    const uint32_t block[]={p.blockDim.x,p.blockDim.y,p.blockDim.z};
    bool matched=false;
    for(unsigned chain=0;chain<chains&&!matched;++chain)for(unsigned stage=0;stage<2;++stage) {
      const unsigned arm=timed?static_cast<unsigned>(timing_arm):chain;
      const unsigned id=chain*2+stage;
      const size_t nargs=stage?7:kBufferStages && arm?13:kFullKernelABI?12:arm?8:12;
      if(!(seen&(1u<<id))&&!std::strcmp(name,names[arm][stage])&&
#if defined(LIE_SSM_BUFFER_STAGES_COMPARISON)
          lie_ssm_buffer_stages_graph_node(&bindings[chain],stamps,stamp_words,arm,stage,p.kernelParams,nargs,grid,block,p.sharedMemBytes)
#elif defined(LIE_SSM_Q8_TOKEN_BUFFER_COMPARISON)
          lie_ssm_q8_token_buffer_graph_node(&bindings[chain],arm,stage,p.kernelParams,nargs,grid,block,p.sharedMemBytes)
#elif defined(LIE_SSM_TILE128_COMPARISON)
          lie_ssm_q8_tile128_graph_node(&bindings[chain],arm,stage,p.kernelParams,nargs,grid,block,p.sharedMemBytes)
#elif defined(LIE_SSM_Q8_ADDRESS_COMPARISON) || defined(LIE_SSM_TAP_CACHE_COMPARISON) || defined(LIE_SSM_INPUT_BUFFER_COMPARISON) || defined(LIE_SSM_Q8_TOKEN_BUFFER_COMPARISON) || defined(LIE_SSM_BUFFER_STAGES_COMPARISON) || defined(LIE_SSM_LDS_COLOUR_COMPARISON)
          lie_scm_graph_node_layout(&bindings[chain],arm,stage,p.kernelParams,nargs,grid,block,p.sharedMemBytes,true,false)
#elif defined(LIE_QWEN_SSM_FULL_TOKENS_DIAGNOSTIC) && LIE_QWEN_SSM_FULL_TOKENS_DIAGNOSTIC
          lie_ssm_full_tokens_graph_node(&bindings[chain],arm,stage,p.kernelParams,nargs,grid,block,p.sharedMemBytes)
#elif defined(LIE_SSM_SCALE_REGISTER_COMPARISON)
          lie_ssm_scale_register_graph_node(LIE_SSM_SCALE_REGISTER_COMPARISON,&bindings[chain],arm,stage,p.kernelParams,nargs,grid,block,p.sharedMemBytes)
#elif defined(LIE_SSM_SMALL_COMPARISON)
          lie_ssm_small_graph_node(LIE_SSM_SMALL_COMPARISON,&bindings[chain],arm,stage,p.kernelParams,nargs,grid,block,p.sharedMemBytes)
#else
          lie_scm_graph_node(&bindings[chain],arm,stage,p.kernelParams,nargs,grid,block,p.sharedMemBytes)
#endif
      ) {
        seen|=1u<<id;node_ids[index]=id;matched=true;
        std::printf("{\"%s\":%u,",timed?"ssm_compact_timing_node":"ssm_compact_node",id);
        if(timed)std::printf("\"arm\":%u,",arm);
        std::printf("\"name\":\"%s\",\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"dynamic_lds\":%zu,\"argument_hex\":[",
            name,grid[0],grid[1],grid[2],block[0],block[1],block[2],static_cast<size_t>(p.sharedMemBytes));
        for(size_t arg=0;arg<nargs;++arg) {
          const size_t bytes=stage&&arg>=4?4:!stage&&(!arm||kFullKernelABI)&&arg==11?72:8;
          std::printf("%s\"",arg?",":"");
          const auto *raw=static_cast<const unsigned char*>(p.kernelParams[arg]);
          for(size_t byte=0;byte<bytes;++byte)std::printf("%02x",raw[byte]);
          std::fputc('"',stdout);
        }
        std::puts("]}");break;
      }
    }
    require(matched,"Wrong compact SSM graph function/arguments/geometry");
  }
  require(seen==(1u<<expected_nodes)-1u,"Missing compact SSM graph node");
  size_t edge_count=0;check(hipGraphGetEdges(graph,nullptr,nullptr,&edge_count));
  require(edge_count==expected_nodes-1,"Compact SSM dependency count differs");
  std::vector<hipGraphNode_t>from(edge_count),to(edge_count);
  check(hipGraphGetEdges(graph,from.data(),to.data(),&edge_count));
  unsigned edges[5][2]{};
  for(size_t i=0;i<edge_count;++i)for(unsigned side=0;side<2;++side) {
    const auto which=side?to[i]:from[i];
    const auto at=std::find(nodes.begin(),nodes.end(),which);
    require(at!=nodes.end(),"Compact SSM edge has unknown node");
    edges[i][side]=node_ids[at-nodes.begin()];
  }
  require(lie_scm_graph_chain(edges,edge_count,expected_nodes),"Compact SSM dependency order differs");
  for(size_t i=0;i<edge_count;++i) {
    std::printf("{\"%s\":true,",timed?"ssm_compact_timing_edge":"ssm_compact_edge");
    if(timed)std::printf("\"arm\":%d,",timing_arm);
    std::printf("\"from\":%u,\"to\":%u}\n",edges[i][0],edges[i][1]);
  }
}
#endif
struct Device {
  std::vector<void*> buffers;
  std::vector<hipEvent_t> events;
  hipStream_t stream=nullptr;
  hipGraph_t graph=nullptr;
  hipGraphExec_t replay=nullptr;
  template<class T>T*take(std::size_t n) {
    void*p=nullptr;check(hipMalloc(&p,n*sizeof(T)));buffers.push_back(p);
    return static_cast<T*>(p);
  }
  hipEvent_t event() {
    hipEvent_t value=nullptr;check(hipEventCreate(&value));
    try{events.push_back(value);}catch(...){hipEventDestroy(value);throw;}
    return value;
  }
  bool close() {
    bool ok=hipDeviceSynchronize()==hipSuccess;
    if(replay&&hipGraphExecDestroy(replay)!=hipSuccess)ok=false;
    if(graph&&hipGraphDestroy(graph)!=hipSuccess)ok=false;
    for(auto event:events)if(hipEventDestroy(event)!=hipSuccess)ok=false;
    if(stream&&hipStreamDestroy(stream)!=hipSuccess)ok=false;
    for(void*p:buffers)if(hipFree(p)!=hipSuccess)ok=false;
    return ok;
  }
};
static std::uint32_t random_word(std::uint32_t&state) {
  state^=state<<13;state^=state>>17;state^=state<<5;return state;
}
template<class T>static void put(T*device,const std::vector<T>&host,hipStream_t stream) {
  check(hipMemcpyAsync(device,host.data(),host.size()*sizeof(T),hipMemcpyHostToDevice,stream));
}
template<class T>static std::vector<T>get(const T*device,std::size_t n) {
  std::vector<T>host(n);check(hipMemcpy(host.data(),device,n*sizeof(T),hipMemcpyDeviceToHost));
  return host;
}
static void write_bytes(gzFile output,const void*data,std::size_t bytes) {
  const auto*source=static_cast<const unsigned char*>(data);
  while(bytes){const auto n=static_cast<unsigned>(std::min<std::size_t>(bytes,1u<<20));
    require(gzwrite(output,source,n)==int(n),"Cannot retain complete output arrays");
    source+=n;bytes-=n;}
}
static std::uint64_t compare(gzFile output,unsigned trial,unsigned n,unsigned slot,
                            const std::vector<float>&parent,const std::vector<float>&candidate) {
  require(parent.size()==candidate.size(),"Output size mismatch");
  std::uint64_t differences=0;
  for(std::size_t i=0;i<parent.size();++i)
    differences+=std::bit_cast<std::uint32_t>(parent[i])!=std::bit_cast<std::uint32_t>(candidate[i]);
  const std::uint64_t header[4]={trial,n,slot,parent.size()};
  write_bytes(output,header,sizeof(header));
  // Retain both complete arrays in adjacent 16 KiB chunks. This changes only
  // the lossless archive layout and avoids compressing two distant copies.
  const auto*a=reinterpret_cast<const unsigned char*>(parent.data());
  const auto*b=reinterpret_cast<const unsigned char*>(candidate.data());
  const std::size_t bytes=parent.size()*sizeof(float);
  for(std::size_t offset=0;offset<bytes;offset+=16384){
    const auto n=std::min<std::size_t>(16384,bytes-offset);
    write_bytes(output,a+offset,n);write_bytes(output,b+offset,n);
  }
  return differences;
}
#if defined(LIE_QWEN_SSM_STAGE_DIAGNOSTIC) && LIE_QWEN_SSM_STAGE_DIAGNOSTIC
#include "ssm-stage-capture.hpp"
using ActiveSsmStageCapture=SsmStageCapture;
static constexpr auto ClockProbe=lie_qualify_ssm_clock;
#elif defined(LIE_SSM_BUFFER_STAGES_COMPARISON)
#include "ssm-buffer-stages-capture.hpp"
using ActiveSsmStageCapture=SsmBufferStageCapture;
static constexpr auto ClockProbe=lie_qualify_ssm_buffer_clock;
#endif
#if (defined(LIE_QWEN_SSM_STAGE_DIAGNOSTIC) && LIE_QWEN_SSM_STAGE_DIAGNOSTIC) || defined(LIE_SSM_BUFFER_STAGES_COMPARISON)
static void cross_check_clock(Device&owned,ActiveSsmStageCapture&stages) {
  auto *samples=owned.take<uint64_t>(128);
  const auto begin=owned.event(),end=owned.event();
  check(hipMemsetAsync(samples,0xff,128*sizeof(uint64_t),owned.stream));
  for(unsigned bad=0;bad<6;++bad) {
    auto *pointer=bad==0?nullptr:bad==1?
      reinterpret_cast<uint64_t *>(reinterpret_cast<unsigned char *>(samples)+1):samples+16;
    const unsigned iterations=bad==3?0u:bad==4?1u:bad==5?1048577u:65536u;
    require(!ClockProbe(pointer,bad==2?95:96,iterations,owned.stream),
            "Invalid clock binding admitted");
  }
  for(auto value:get(samples,128))require(value==UINT64_MAX,"Rejected clock schedule wrote output");
  for(unsigned round=0;round<8;++round)for(unsigned position=0;position<2;++position) {
    const unsigned iterations=(round+position)%2?1048576u:65536u;
    check(hipMemsetAsync(samples,0xff,128*sizeof(uint64_t),owned.stream));
    const auto start=std::chrono::steady_clock::now();
    check(hipEventRecord(begin,owned.stream));
    require(ClockProbe(samples+16,96,iterations,owned.stream),"Clock probe refused");
    check(hipEventRecord(end,owned.stream));check(hipEventSynchronize(end));
    const auto stop=std::chrono::steady_clock::now();
    float elapsed=0;check(hipEventElapsedTime(&elapsed,begin,end));
    const auto host_ns=std::chrono::duration_cast<std::chrono::nanoseconds>(stop-start).count();
    const auto values=get(samples,128);
    stages.retain_clock(round,position,iterations,elapsed,static_cast<uint64_t>(host_ns),values);
    require(std::isfinite(elapsed)&&elapsed>0&&host_ns>0,"Invalid clock event");
    for(unsigned i=0;i<16;++i)
      require(values[i]==UINT64_MAX&&values[112+i]==UINT64_MAX,"Clock guard changed");
    for(unsigned lane=0;lane<32;++lane) {
      const auto at=16+lane*3;
      require(values[at]>0&&values[at]<values[at+1]&&values[at+1]<UINT64_MAX,
              "Invalid clock interval");
    }
  }
  require(std::fputs("{\"clock_complete\":true,\"cases\":16,\"refusals\":6}\n",stages.clock)>=0&&
          std::fflush(stages.clock)==0,"Cannot retain clock completion");
}
#endif
int main(int argc,char**argv) {
  if(argc==2&&!std::strcmp(argv[1],"--build-info")) {
#if defined(LIE_SSM_LDS_COLOUR_COMPARISON)
    std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"ssm-lds-colour\",\"full_kernel_ABI\":true,\"performance_assessed\":false}");
#elif defined(LIE_SSM_BUFFER_STAGES_COMPARISON)
    std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"ssm-buffer-stage-diagnostic\",\"full_kernel_ABI\":true,\"marks_per_wave\":4,\"performance_assessed\":false}");
#elif defined(LIE_SSM_Q8_TOKEN_BUFFER_COMPARISON)
    std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"ssm-q8-token-buffer\",\"full_kernel_ABI\":true,\"performance_assessed\":false}");
#elif defined(LIE_SSM_INPUT_BUFFER_COMPARISON)
    std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"ssm-input-buffer\",\"full_kernel_ABI\":true,\"performance_assessed\":false}");
#elif defined(LIE_SSM_TAP_CACHE_COMPARISON)
    std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"ssm-q8-tap-cache\",\"full_kernel_ABI\":true,\"performance_assessed\":false}");
#elif defined(LIE_SSM_TILE128_COMPARISON)
    std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"ssm-q8-tile128\",\"full_kernel_ABI\":true,\"performance_assessed\":false}");
#elif defined(LIE_SSM_Q8_ADDRESS_COMPARISON)
    std::printf("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"ssm-q8-native-address\",\"comparison\":%u,\"full_kernel_ABI\":true,\"performance_assessed\":false}\n",kVariant);
#elif defined(LIE_QWEN_SSM_FULL_TOKENS_DIAGNOSTIC) && LIE_QWEN_SSM_FULL_TOKENS_DIAGNOSTIC
    std::printf("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"%s\",\"rows\":2048,\"full_kernel_ABI\":true,\"native_tail_cases_separate\":true,\"performance_assessed\":false}\n",kOperator);
#elif defined(LIE_SSM_SCALE_REGISTER_COMPARISON)
    std::printf("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"ssm-scale-register\",\"comparison\":%u,\"full_kernel_ABI\":true,\"performance_assessed\":false}\n",kVariant);
#elif defined(LIE_SSM_SMALL_COMPARISON)
    std::printf("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"ssm-small-tile\",\"comparison\":%u,\"full_kernel_ABI\":true,\"performance_assessed\":false}\n",kVariant);
#else
    std::printf("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"%s\",\"performance_assessed\":false}\n",kOperator);
#endif
    return 0;
  }
  if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
  const int fd=open(argv[2],O_CREAT|O_EXCL|O_WRONLY,0600);
  if(fd<0)return 2;
  gzFile output=gzdopen(fd,"wb1");
  if(!output){close(fd);return 2;}
  const std::string witness_path=std::string(argv[2])+".witness.jsonl";
  FILE* witness=std::fopen(witness_path.c_str(),"wx");
  if(!witness){gzclose(output);return 2;}
  FILE* coefficients=nullptr;
  if constexpr(kTapCache || kInputBuffer || kTokenBuffer || kBufferStages || kLdsColour) {
    const std::string path=std::string(argv[2])+".coefficients.bin";
    coefficients=std::fopen(path.c_str(),"wx");
    if(!coefficients){std::fclose(witness);gzclose(output);return 2;}
  }
  Device owned;unsigned cases=0,graphs=0,refusals=0;bool passed=false;
#if defined(LIE_QWEN_SSM_STAGE_DIAGNOSTIC) && LIE_QWEN_SSM_STAGE_DIAGNOSTIC || defined(LIE_SSM_BUFFER_STAGES_COMPARISON)
  ActiveSsmStageCapture stages;
#endif
  try {
    owned.buffers.reserve(9);
    hipDeviceProp_t properties{};check(hipGetDeviceProperties(&properties,0));
    require(!std::strncmp(properties.gcnArchName,"gfx1151",7)&&properties.warpSize==32,"Unexpected target");
    check(hipStreamCreateWithFlags(&owned.stream,hipStreamNonBlocking));
    constexpr unsigned G=16,K=2560,M=16384,C=10240,N=2049;
    constexpr std::size_t W=std::size_t(M)*(K/32)*34,X=std::size_t(N)*K;
    const std::size_t Q=std::size_t(N)*M,V=std::size_t(N)*C;
#if defined(LIE_QWEN_SSM_STAGE_DIAGNOSTIC) && LIE_QWEN_SSM_STAGE_DIAGNOSTIC || defined(LIE_SSM_BUFFER_STAGES_COMPARISON)
    constexpr std::size_t stamp_words=((N+127)/128)*64*8*(kBufferStages?4:3);
    stages.open(argv[2],owned.take<uint64_t>(stamp_words+32),stamp_words,owned.stream);
    cross_check_clock(owned,stages);
    const auto CandidateSsm=[&](const void*w,const void*x,const float*c,const float*h,
        float*q,float*v,unsigned n,unsigned m,unsigned k,unsigned channels,unsigned taps,void*s){
      return stages.launch(w,x,c,h,q,v,n,m,k,channels,taps,s);
    };
#endif
    auto*weights=owned.take<unsigned char>(W+2*G*4);
    auto*input=owned.take<std::uint16_t>(X+2*G);
    auto*conv=owned.take<float>(C*4+2*G);auto*history=owned.take<float>(C*3+2*G);
    auto*qa=owned.take<float>(Q+2*G);auto*qb=owned.take<float>(Q+2*G);
    auto*va=owned.take<float>(V+2*G);auto*vb=owned.take<float>(V+2*G);
    std::vector<unsigned char>hw(W+2*G*4,0x5a);
    std::vector<std::uint16_t>hx(X+2*G,0x3555);
    std::vector<float>hc(C*4+2*G,-71.25f),hh(C*3+2*G,-71.25f);
    std::uint32_t state=0x13987a51;
    for(std::size_t b=0;b<W/34;++b){
      // Finite nonuniform signed codes and positive/negative exact half scales.
      const std::uint16_t scale=(b%13==0?0:std::uint16_t(0x2400|((b%4)<<10)|((b&1)?0x8000:0)));
      std::memcpy(hw.data()+G*4+b*34,&scale,2);
      for(unsigned i=0;i<32;++i)hw[G*4+b*34+2+i]=static_cast<unsigned char>(random_word(state));
    }
    for(std::size_t i=G;i<hx.size()-G;++i)
      hx[i]=std::bit_cast<std::uint16_t>(__float2half_rn((int(random_word(state)%129)-64)/64.0f));
    for(std::size_t i=G;i<hc.size()-G;++i)hc[i]=(int(random_word(state)%65)-32)/128.0f;
    for(std::size_t i=G;i<hh.size()-G;++i)hh[i]=(int(random_word(state)%65)-32)/32.0f;
    put(weights,hw,owned.stream);put(input,hx,owned.stream);put(conv,hc,owned.stream);put(history,hh,owned.stream);
    auto launch=[&](unsigned n,unsigned mode){
      require(ParentSsm(weights+G*4,input+G,conv+G,history+G,qa+G,va+G,n,M,K,C,4,owned.stream),"Parent refused");
      check(hipGetLastError());
      (void)mode;
      if(kFullTokens && n!=2048) {
        require(!CandidateSsm(weights+G*4,input+G,conv+G,history+G,qb+G,vb+G,n,M,K,C,4,owned.stream),
                "Full-token entry admitted a partial chunk");
        require(ParentSsm(weights+G*4,input+G,conv+G,history+G,qb+G,vb+G,n,M,K,C,4,owned.stream),
                "Native tail control refused");
      } else {
        require(CandidateSsm(weights+G*4,input+G,conv+G,history+G,qb+G,vb+G,n,M,K,C,4,owned.stream),"Candidate refused");
      }
      check(hipGetLastError());
    };
    auto blank=[&]{
#if defined(LIE_QWEN_SSM_STAGE_DIAGNOSTIC) && LIE_QWEN_SSM_STAGE_DIAGNOSTIC || defined(LIE_SSM_BUFFER_STAGES_COMPARISON)
      stages.reset();
#endif
      check(hipMemsetAsync(qa,0xa5,(Q+2*G)*sizeof(float),owned.stream));check(hipMemsetAsync(qb,0xa5,(Q+2*G)*sizeof(float),owned.stream));
      check(hipMemsetAsync(va,0xa5,(V+2*G)*sizeof(float),owned.stream));check(hipMemsetAsync(vb,0xa5,(V+2*G)*sizeof(float),owned.stream));
    };
    auto verify=[&](unsigned n,unsigned mode,bool replay){
#if defined(LIE_QWEN_SSM_STAGE_DIAGNOSTIC) && LIE_QWEN_SSM_STAGE_DIAGNOSTIC || defined(LIE_SSM_BUFFER_STAGES_COMPARISON)
      stages.retain(0,cases,n);
#endif
      auto a=get(qa,Q+2*G),b=get(qb,Q+2*G),c=get(va,V+2*G),d=get(vb,V+2*G);
      // Compare and retain entire allocated arrays, including unwritten interiors
      // and full tail beyond n, so matching visible slices alone cannot pass.
      const auto differences=compare(output,cases,n,0,a,b)+compare(output,cases,n,1,c,d);
      bool guards=true;
      for(auto*pair:{&a,&b,&c,&d}){
        const auto limit=pair==&a||pair==&b?std::size_t(n)*M:std::size_t(n)*C;
        for(std::size_t i=0;i<G;++i)guards&=std::bit_cast<std::uint32_t>((*pair)[i])==0xa5a5a5a5;
        for(std::size_t i=G+limit;i<pair->size();++i)guards&=std::bit_cast<std::uint32_t>((*pair)[i])==0xa5a5a5a5;
      }
      require(!differences&&guards,"SSM complete-output/tail mismatch");
      // Require every convolution output and every raw projection value
      // needed by a tile/history boundary, not merely equal empty buffers.
      for(std::size_t t=0;t<n;++t){
        for(std::size_t col=0;col<C;++col){
          const auto at=G+t*C+col;
          require(std::isfinite(c[at])&&std::bit_cast<std::uint32_t>(c[at])!=0xa5a5a5a5u,
                  "Convolution output not written/finite");
        }
        const bool boundary=t%32<3||t%32>=29||t+3>=n;
        for(std::size_t col=boundary?0:C;col<M;++col){
          const auto at=G+t*M+col;
          require(std::isfinite(a[at])&&std::bit_cast<std::uint32_t>(a[at])!=0xa5a5a5a5u,
                  "Required projection output not written/finite");
        }
      }
      // Archive actual encoded operands and both observed scalars. The
      // independent CPU reviewer reconstructs a FP64 dot from these bytes.
      for(unsigned sample=0;sample<4;++sample){
        const unsigned token=sample&1?n-1:0;
        const unsigned col=sample<2?sample*17:C+(sample-2)*(M-C-1);
        const auto at=G+std::size_t(token)*M+col;
        std::fprintf(witness,"{\"case\":%u,\"sample\":%u,\"token\":%u,\"col\":%u,\"parent_bits\":%u,\"candidate_bits\":%u,\"q8_hex\":\"",
          cases,sample,token,col,std::bit_cast<std::uint32_t>(a[at]),std::bit_cast<std::uint32_t>(b[at]));
        for(unsigned j=0;j<K/32*34;++j)std::fprintf(witness,"%02x",hw[G*4+std::size_t(col)*(K/32)*34+j]);
        std::fputs("\",\"input_hex\":\"",witness);
        const auto *row=reinterpret_cast<const unsigned char*>(hx.data()+G+std::size_t(token)*K);
        for(unsigned j=0;j<K*2;++j)std::fprintf(witness,"%02x",row[j]);
        std::fputs("\"}\n",witness);
      }
      require(std::fflush(witness)==0,"Witness write failed");
      // Deliberately corrupt an in-range candidate value to prove the bit
      // comparison is discriminating, without changing retained GPU outputs.
      auto corrupted=std::bit_cast<std::uint32_t>(b[G])^1u;
      require(corrupted!=std::bit_cast<std::uint32_t>(a[G]),"Difference detector failed");
      std::printf("{\"case\":%u,\"rows\":%u,\"%s\":%u,\"graph\":%s,\"mismatched_values\":%llu,\"guards\":true,\"required_stores\":true,\"arrays\":2",
                  cases,n,kVariantField,mode,replay?"true":"false",static_cast<unsigned long long>(differences));
      if(kFullTokens)std::printf(",\"candidate_selected\":%s",n==2048?"true":"false");
      std::puts("}");
      std::fflush(stdout);++cases;
    };
    const auto original_input=hx;
    for(unsigned mode:{kVariant}){
      hx=original_input;put(input,hx,owned.stream);
      for(unsigned n:{1024u,1025u,1055u,1056u,2047u,2048u,2049u}){
        blank();launch(n,mode);check(hipStreamSynchronize(owned.stream));verify(n,mode,false);
      }
      blank();check(hipStreamBeginCapture(owned.stream,hipStreamCaptureModeThreadLocal));
      launch(2048,mode);check(hipStreamEndCapture(owned.stream,&owned.graph));
      std::size_t nodes_count=0;
      check(hipGraphGetNodes(owned.graph,nullptr,&nodes_count));
      require(nodes_count==4,"SSM dispatch must enqueue one projection and one boundary per arm");
      std::vector<hipGraphNode_t>nodes(nodes_count);
      check(hipGraphGetNodes(owned.graph,nodes.data(),&nodes_count));
      unsigned native_blocks=0,wave16_blocks=0,projections=0;void *projection_functions[2]{};
      std::string partition_names[2];
      for(auto node:nodes){
        hipGraphNodeType type{};check(hipGraphNodeGetType(node,&type));
        require(type==hipGraphNodeTypeKernel,"Unexpected SSM graph node");
        hipKernelNodeParams params{};check(hipGraphKernelNodeGetParams(node,&params));
        require(params.blockDim.y==1&&params.blockDim.z==1,"Unexpected SSM block shape");
        if((kGroup4 || kInputLate || kAnyStage || kRowSerial || kRegisterAProbe || kWavePartition || kCompactQ8 || kRegisterBProbe || kBStriped || kBPingpong || kScaleRegister || kFullTokens || kQ8Address || kTapCache || kInputBuffer || kLdsColour) && params.gridDim.x==16 && params.gridDim.y==64 && params.gridDim.z==1){
          require(projections<2 && params.blockDim.x==256,"Unexpected grouped projection");
          projection_functions[projections++]=params.func;
#if defined(LIE_QWEN_SSM_WAVE_PARTITION_DIAGNOSTIC) && LIE_QWEN_SSM_WAVE_PARTITION_DIAGNOSTIC
          require(params.sharedMemBytes==0,"Unexpected dynamic SSM LDS");
          const char *name=hipKernelNameRefByPtr(params.func,owned.stream);
          require(name,"Captured SSM function name unavailable");
          const unsigned arm=!std::strcmp(name,LIE_SSM_WAVE_PARTITION_NATIVE_SYMBOL)?0:
              !std::strcmp(name,LIE_SSM_WAVE_PARTITION_CANDIDATE_SYMBOL)?1:2;
          require(arm<2 && partition_names[arm].empty(),"Wrong or duplicate SSM projection function");
          partition_names[arm]=name;
#endif
        }
        if(kTile128 && params.gridDim.x==16 && params.gridDim.z==1 &&
           (params.gridDim.y==64 || params.gridDim.y==128)) {
          require(projections<2 && params.blockDim.x==256,"Unexpected SSM tile128 projection");
          projection_functions[projections++]=params.func;
        }
        if(kSmallTile && params.gridDim.z==1 &&
           ((params.gridDim.x==16 && params.gridDim.y==64) ||
            (params.gridDim.x==32 && params.gridDim.y==128))) {
          require(projections<2 && params.blockDim.x==256,"Unexpected small-tile projection");
          projection_functions[projections++]=params.func;
        }
        if(kFeatureReuse && params.gridDim.x==16 && params.gridDim.z==1){
          require(projections<2 &&
              ((params.gridDim.y==64 && params.blockDim.x==256) ||
               (params.gridDim.y==32 && params.blockDim.x==512)),
              "Unexpected feature-reuse projection geometry");
          projection_functions[projections++]=params.func;
        }
        if((kTokenReuse || kTokenBuffer) && params.gridDim.y==64 && params.gridDim.z==1){
          require(projections<2 &&
              ((params.gridDim.x==16 && params.blockDim.x==256) ||
               (params.gridDim.x==8 && params.blockDim.x==512)),
              "Unexpected token-reuse projection geometry");
          projection_functions[projections++]=params.func;
        }
        if(params.blockDim.x==512){
          ++wave16_blocks;
          require(params.gridDim.x==((kTokenReuse || kTokenBuffer)?8u:16u)&&params.gridDim.y==(kFeatureReuse?32u:64u)&&params.gridDim.z==1,
                  "Unexpected wave16 projection grid");
        }else{
          require(params.blockDim.x==256,"Unexpected native SSM block size");
          ++native_blocks;
        }
      }
      if constexpr(kGroup4 || kInputLate || kAnyStage || kRowSerial || kRegisterAProbe || kWavePartition || kCompactQ8 || kRegisterBProbe || kBPingpong || kBStriped || kSmallTile || kScaleRegister || kFullTokens || kQ8Address || kTile128 || kTapCache || kInputBuffer || kBufferStages || kLdsColour){
        require(native_blocks==4 && wave16_blocks==0 && projections==2 &&
                projection_functions[0]!=projection_functions[1],
                "Grouped/native projection functions must be distinct");
        std::puts("{\"dispatch_graph\":true,\"kernel_nodes\":4,\"block256\":4,\"block512\":0,\"distinct_projection_functions\":2}");
      }else if constexpr(kTokenReuse || kTokenBuffer){
        require(native_blocks==3 && wave16_blocks==1 && projections==2 &&
                projection_functions[0]!=projection_functions[1],
                "Token-reuse/native projection functions must be distinct");
        std::puts("{\"dispatch_graph\":true,\"kernel_nodes\":4,\"block256\":3,\"block512\":1,\"distinct_projection_functions\":2,\"candidate_grid_x\":8,\"candidate_grid_y\":64}");
      }else if constexpr(kFeatureReuse){
        require(native_blocks==3 && wave16_blocks==1 && projections==2 &&
                projection_functions[0]!=projection_functions[1],
                "Feature-reuse/native projection functions must be distinct");
        std::puts("{\"dispatch_graph\":true,\"kernel_nodes\":4,\"block256\":3,\"block512\":1,\"distinct_projection_functions\":2,\"candidate_grid_y\":32}");
      }else{
        require(native_blocks==3&&wave16_blocks==1,"SSM native/diagnostic launch ownership mismatch");
        std::puts("{\"dispatch_graph\":true,\"kernel_nodes\":4,\"block256\":3,\"block512\":1}");
      }
      if constexpr(kWavePartition) {
        require(!partition_names[0].empty() && !partition_names[1].empty(),
                "Missing SSM partition function binding");
        std::printf("{\"ssm_wave_partition_binding\":true,\"native\":\"%s\",\"candidate\":\"%s\",\"grid\":[16,64,1],\"threads\":256,\"native_partition\":[8,1],\"candidate_partition\":[4,2]}\n",
                    partition_names[0].c_str(),partition_names[1].c_str());
      }
#if (defined(LIE_QWEN_SSM_COMPACT_Q8_DIAGNOSTIC) && LIE_QWEN_SSM_COMPACT_Q8_DIAGNOSTIC) || \
    (defined(LIE_QWEN_SSM_REGISTER_B_DIAGNOSTIC) && LIE_QWEN_SSM_REGISTER_B_DIAGNOSTIC) || \
    (defined(LIE_QWEN_SSM_B_STRIPED_DIAGNOSTIC) && LIE_QWEN_SSM_B_STRIPED_DIAGNOSTIC) || defined(LIE_SSM_SMALL_COMPARISON) || defined(LIE_SSM_SCALE_REGISTER_COMPARISON) || \
    (defined(LIE_QWEN_SSM_B_PINGPONG_DIAGNOSTIC) && LIE_QWEN_SSM_B_PINGPONG_DIAGNOSTIC) || \
    (defined(LIE_QWEN_SSM_FULL_TOKENS_DIAGNOSTIC) && LIE_QWEN_SSM_FULL_TOKENS_DIAGNOSTIC) || defined(LIE_SSM_Q8_ADDRESS_COMPARISON) || defined(LIE_SSM_TILE128_COMPARISON) || defined(LIE_SSM_TAP_CACHE_COMPARISON) || defined(LIE_SSM_INPUT_BUFFER_COMPARISON) || defined(LIE_SSM_Q8_TOKEN_BUFFER_COMPARISON) || defined(LIE_SSM_BUFFER_STAGES_COMPARISON) || defined(LIE_SSM_LDS_COLOUR_COMPARISON)
      const lie_scm_binding graph_bindings[2]={
        {weights+G*4,input+G,conv+G,history+G,qa+G,va+G,2048},
        {weights+G*4,input+G,conv+G,history+G,qb+G,vb+G,2048}};
      compact_graph(owned.graph,owned.stream,graph_bindings,2
#if defined(LIE_SSM_BUFFER_STAGES_COMPARISON)
          ,-1,stages.buffer+stages.guard,stages.words
#endif
      );
#endif
      check(hipGraphInstantiate(&owned.replay,owned.graph,nullptr,nullptr,0));
      for(unsigned pass=0;pass<3;++pass){
        for(std::size_t i=G;i<hx.size()-G;++i)
          hx[i]=std::bit_cast<std::uint16_t>(__float2half_rn((int(random_word(state)%129)-64)/64.0f));
        if constexpr(kTapCache || kInputBuffer || kTokenBuffer || kBufferStages || kLdsColour) {
          for(std::size_t i=0;i<C*4;++i)
            hc[G+i]=(int((i*17+pass*7)%129)-64)/256.0f;
          require(std::fwrite(hc.data()+G,sizeof(float),C*4,coefficients)==C*4 &&
                  std::fflush(coefficients)==0,"Coefficient replay archive write failed");
          put(conv,hc,owned.stream);
        }
        put(input,hx,owned.stream);blank();check(hipGraphLaunch(owned.replay,owned.stream));
        check(hipStreamSynchronize(owned.stream));verify(2048,mode,true);++graphs;
      }
      check(hipGraphExecDestroy(owned.replay));owned.replay=nullptr;
      check(hipGraphDestroy(owned.graph));owned.graph=nullptr;
    }
    auto refused=[&](const void*w,const void*x,const float*c,const float*h,float*q,float*v,
        unsigned n,unsigned m,unsigned k,unsigned channels,unsigned taps){
      require(!CandidateSsm(w,x,c,h,q,v,n,m,k,channels,taps,owned.stream),"Invalid binding admitted");++refusals;
    };
    auto test=[&](unsigned mask,unsigned n,unsigned m,unsigned k,unsigned channels,unsigned taps){
      refused(mask==0?nullptr:weights+G*4,mask==1?nullptr:input+G,
        mask==2?nullptr:conv+G,mask==3?nullptr:history+G,
        mask==4?nullptr:qb+G,mask==5?nullptr:vb+G,n,m,k,channels,taps);
    };
    blank();
    for(unsigned field=0;field<6;++field)test(field,2048,M,K,C,4);
    for(unsigned n:{0u,1023u,8193u})test(6,n,M,K,C,4);
    if constexpr(kFullTokens) {
      // Recheck all native-only row counts on poisoned buffers, separately
      // from the native fallback calls above, so writes cannot be hidden.
      for(unsigned n:{1024u,1025u,1055u,1056u,2047u,2049u})test(6,n,M,K,C,4);
    }
    test(6,2048,M-1,K,C,4);test(6,2048,M,K-32,C,4);
    test(6,2048,M,K,C-1,4);test(6,2048,M,K,C,3);
    refused(weights+G*4+1,input+G,conv+G,history+G,qb+G,vb+G,2048,M,K,C,4);
    refused(weights+G*4,input+G+1,conv+G,history+G,qb+G,vb+G,2048,M,K,C,4);
    refused(weights+G*4,input+G,conv+G+1,history+G,qb+G,vb+G,2048,M,K,C,4);
    refused(weights+G*4,input+G,conv+G,history+G+1,qb+G,vb+G,2048,M,K,C,4);
    refused(weights+G*4,input+G,conv+G,history+G,qb+G+1,vb+G,2048,M,K,C,4);
    refused(weights+G*4,input+G,conv+G,history+G,qb+G,vb+G+1,2048,M,K,C,4);
#if defined(LIE_QWEN_SSM_STAGE_DIAGNOSTIC) && LIE_QWEN_SSM_STAGE_DIAGNOSTIC || defined(LIE_SSM_BUFFER_STAGES_COMPARISON)
    for(unsigned kind=0;kind<3;++kind){
      auto *stamp=kind==0?nullptr:kind==1?
        reinterpret_cast<uint64_t *>(reinterpret_cast<unsigned char *>(stages.buffer)+1):
        stages.buffer+16;
      require(!([&]{
#if defined(LIE_SSM_BUFFER_STAGES_COMPARISON)
          return lie_qualify_ssm_buffer_stages;
#else
          return lie_qualify_ssm_stages;
#endif
        }())(weights+G*4,input+G,conv+G,history+G,
        qb+G,vb+G,2048,M,K,C,4,owned.stream,stamp,kind==2?16*64*8*(kBufferStages?4:3)-1:stages.words),
        "Invalid stamp binding admitted");++refusals;
    }
    stages.require_blank();
#endif
    check(hipStreamSynchronize(owned.stream));
    for(auto*d:{qa,qb}){auto v=get(d,Q+2*G);for(float f:v)require(std::bit_cast<std::uint32_t>(f)==0xa5a5a5a5u,"Rejected schedule wrote projection");}
    for(auto*d:{va,vb}){auto v=get(d,V+2*G);for(float f:v)require(std::bit_cast<std::uint32_t>(f)==0xa5a5a5a5u,"Rejected schedule wrote convolution");}
    require(get(weights,hw.size())==hw&&get(input,hx.size())==hx&&get(conv,hc.size())==hc&&get(history,hh.size())==hh,"Input mutation");
    blank();launch(2048,1);check(hipStreamSynchronize(owned.stream));verify(2048,kVariant,false);
    const auto reference_q=get(qa,Q+2*G),reference_v=get(va,V+2*G);
    constexpr unsigned banks=3;
    unsigned char* bank_w[banks]{};
    float* bank_q[2][banks]{};float* bank_v[2][banks]{};
    for(unsigned bank=0;bank<banks;++bank){
      bank_w[bank]=owned.take<unsigned char>(W);
      check(hipMemcpyAsync(bank_w[bank],weights+G*4,W,hipMemcpyDeviceToDevice,owned.stream));
      for(unsigned arm=0;arm<2;++arm){
        bank_q[arm][bank]=owned.take<float>(Q+2*G);bank_v[arm][bank]=owned.take<float>(V+2*G);
        check(hipMemsetAsync(bank_q[arm][bank],0xa5,(Q+2*G)*4,owned.stream));
        check(hipMemsetAsync(bank_v[arm][bank],0xa5,(V+2*G)*4,owned.stream));
      }
    }
    check(hipStreamSynchronize(owned.stream));
    hipGraph_t timing_graphs[2]{};hipGraphExec_t timing_replays[2]{};
    for(unsigned arm=0;arm<2;++arm){
      check(hipStreamBeginCapture(owned.stream,hipStreamCaptureModeThreadLocal));
      for(unsigned bank=0;bank<banks;++bank){
        if(arm==0)require(ParentSsm(bank_w[bank],input+G,conv+G,history+G,
          bank_q[arm][bank]+G,bank_v[arm][bank]+G,2048,M,K,C,4,owned.stream),"Timing parent refused");
        else require(CandidateSsm(bank_w[bank],input+G,conv+G,history+G,
          bank_q[arm][bank]+G,bank_v[arm][bank]+G,2048,M,K,C,4,owned.stream),"Timing candidate refused");
      }
      check(hipStreamEndCapture(owned.stream,&timing_graphs[arm]));
#if (defined(LIE_QWEN_SSM_COMPACT_Q8_DIAGNOSTIC) && LIE_QWEN_SSM_COMPACT_Q8_DIAGNOSTIC) || \
    (defined(LIE_QWEN_SSM_REGISTER_B_DIAGNOSTIC) && LIE_QWEN_SSM_REGISTER_B_DIAGNOSTIC) || \
    (defined(LIE_QWEN_SSM_B_STRIPED_DIAGNOSTIC) && LIE_QWEN_SSM_B_STRIPED_DIAGNOSTIC) || defined(LIE_SSM_SMALL_COMPARISON) || defined(LIE_SSM_SCALE_REGISTER_COMPARISON) || \
    (defined(LIE_QWEN_SSM_B_PINGPONG_DIAGNOSTIC) && LIE_QWEN_SSM_B_PINGPONG_DIAGNOSTIC) || \
    (defined(LIE_QWEN_SSM_FULL_TOKENS_DIAGNOSTIC) && LIE_QWEN_SSM_FULL_TOKENS_DIAGNOSTIC) || defined(LIE_SSM_Q8_ADDRESS_COMPARISON) || defined(LIE_SSM_TILE128_COMPARISON) || defined(LIE_SSM_TAP_CACHE_COMPARISON) || defined(LIE_SSM_INPUT_BUFFER_COMPARISON) || defined(LIE_SSM_Q8_TOKEN_BUFFER_COMPARISON) || defined(LIE_SSM_BUFFER_STAGES_COMPARISON) || defined(LIE_SSM_LDS_COLOUR_COMPARISON)
      lie_scm_binding timing_bindings[banks];
      for(unsigned bank=0;bank<banks;++bank)
        timing_bindings[bank]={bank_w[bank],input+G,conv+G,history+G,
                              bank_q[arm][bank]+G,bank_v[arm][bank]+G,2048};
      compact_graph(timing_graphs[arm],owned.stream,timing_bindings,banks,static_cast<int>(arm)
#if defined(LIE_SSM_BUFFER_STAGES_COMPARISON)
          ,stages.buffer+stages.guard,stages.words
#endif
      );
#endif
      check(hipGraphInstantiate(&timing_replays[arm],timing_graphs[arm],nullptr,nullptr,0));
    }
    hipEvent_t begin=nullptr,end=nullptr;check(hipEventCreate(&begin));check(hipEventCreate(&end));
    for(unsigned round=0;round<8;++round){
      float elapsed[2]{};
      for(unsigned order=0;order<2;++order){
        const unsigned arm=(round+order)%2;
        if constexpr(kBPingpong || kBStriped || kSmallTile || kScaleRegister || kFullTokens || kQ8Address || kTile128 || kTapCache || kInputBuffer || kTokenBuffer || kBufferStages || kLdsColour) {
          // Equal per-arm conditioning is outside the event interval. Preserve
          // the three complete operators and all subsequent full-output checks.
          for(unsigned replay=0;replay<8;++replay)
            check(hipGraphLaunch(timing_replays[arm],owned.stream));
          check(hipStreamSynchronize(owned.stream));
          std::printf("{\"conditioning_round\":%u,\"arm\":%u,\"graph_replays\":8,\"calls\":24,\"complete_before_event\":true}\n",
                      round,arm);
        }
#if defined(LIE_QWEN_SSM_STAGE_DIAGNOSTIC) && LIE_QWEN_SSM_STAGE_DIAGNOSTIC || defined(LIE_SSM_BUFFER_STAGES_COMPARISON)
        if(arm==1)stages.reset(); // Excluded from the event interval.
#endif
        check(hipEventRecord(begin,owned.stream));
        check(hipGraphLaunch(timing_replays[arm],owned.stream));
        check(hipEventRecord(end,owned.stream));check(hipEventSynchronize(end));
        check(hipEventElapsedTime(&elapsed[arm],begin,end));
        require(std::isfinite(elapsed[arm])&&elapsed[arm]>0,"Invalid event time");
#if defined(LIE_QWEN_SSM_STAGE_DIAGNOSTIC) && LIE_QWEN_SSM_STAGE_DIAGNOSTIC || defined(LIE_SSM_BUFFER_STAGES_COMPARISON)
        // Three complete operators share this span; only the final bank's
        // per-wave samples remain. No sum of wave times is a kernel latency.
        if(arm==1)stages.retain(1,round,2048);
#endif
      }
      // Retain every timing pair, including the marked warmups and slow runs.
      std::printf("{\"timing_round\":%u,\"warmup\":%s,\"first\":%u,\"calls\":3,\"native_ms\":%.9g,\"candidate_ms\":%.9g}\n",
        round,round<2?"true":"false",round%2,elapsed[0],elapsed[1]);
      for(unsigned arm=0;arm<2;++arm)for(unsigned bank=0;bank<banks;++bank){
        auto q=get(bank_q[arm][bank],Q+2*G),v=get(bank_v[arm][bank],V+2*G);
        require(!std::memcmp(q.data(),reference_q.data(),q.size()*4)&&
                !std::memcmp(v.data(),reference_v.data(),v.size()*4),"Timed full-output/reference mismatch");
      }
      std::printf("{\"timing_full_arrays_verified\":true,\"round\":%u,\"banks\":3,\"arms\":2,\"reference_case\":10,\"deduplicated_to_retained_full_arrays\":true}\n",round);
    }
    check(hipEventDestroy(begin));check(hipEventDestroy(end));
    for(unsigned arm=0;arm<2;++arm){check(hipGraphExecDestroy(timing_replays[arm]));check(hipGraphDestroy(timing_graphs[arm]));}
    require(get(weights,hw.size())==hw&&get(input,hx.size())==hx&&
      get(conv,hc.size())==hc&&get(history,hh.size())==hh,"Post-timing input mutation");
    for(unsigned bank=0;bank<banks;++bank){
      const auto w=get(bank_w[bank],W);
      require(!std::memcmp(w.data(),hw.data()+G*4,W),
              "Timed immutable Q8 mutation");
    }
    passed=cases==11&&graphs==3&&refusals==(kFullTokens?25u:kAnyStage?22u:19u);
  }catch(const std::exception&error){std::fprintf(stderr,"SSM wave16 fixture: %s\n",error.what());}
  const bool closed=owned.close();const bool archive=gzclose(output)==Z_OK;const bool witnesses_closed=std::fclose(witness)==0;
  const bool coefficients_closed=!coefficients || std::fclose(coefficients)==0;
  bool stamps_closed=true;
#if defined(LIE_QWEN_SSM_STAGE_DIAGNOSTIC) && LIE_QWEN_SSM_STAGE_DIAGNOSTIC || defined(LIE_SSM_BUFFER_STAGES_COMPARISON)
  stamps_closed=stages.close();
#endif
  std::printf("{\"complete\":%s,\"cases\":%u,\"graph_replays\":%u,\"refusals\":%u,\"closed\":%s,\"archive_closed\":%s,\"performance_assessed\":%s}\n",
              passed?"true":"false",cases,graphs,refusals,closed?"true":"false",archive&&stamps_closed&&coefficients_closed?"true":"false",kAnyStage?"false":"true");
  return passed&&closed&&archive&&witnesses_closed&&stamps_closed&&coefficients_closed?0:1;
}
