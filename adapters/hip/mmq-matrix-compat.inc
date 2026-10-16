// SPDX-License-Identifier: MIT
#pragma once

#include "common.hpp"
#include "vecdotq.hpp"
#include "mma.hpp"
#include <climits>
#include <cstdint>
#include <type_traits>
using namespace ggml_hip_mma;

#define MMQ_DP4A_MAX_BATCH_SIZE 64 // Max. batch size to use for dp4a MMQ kernels when FP16 tensor cores are available.
#define MMQ_ITER_K             256
#define MMQ_ITER_K_FP4         512
#define MMQ_NWARPS               8
#define MMQ_TILE_NE_K 32
#define MMQ_DP4A_TXS_Q4_0    tile_x_sizes{mmq_y*MMQ_TILE_NE_K   + mmq_y, mmq_y*MMQ_TILE_NE_K/QI4_0   + mmq_y/QI4_0,     0}
#define MMQ_DP4A_TXS_Q4_1    tile_x_sizes{mmq_y*MMQ_TILE_NE_K   + mmq_y, mmq_y*MMQ_TILE_NE_K/QI4_1   + mmq_y/QI4_1,     0}
#define MMQ_DP4A_TXS_Q8_0    tile_x_sizes{mmq_y*MMQ_TILE_NE_K*2 + mmq_y, mmq_y*MMQ_TILE_NE_K*2/QI8_0 + mmq_y/(QI8_0/2), 0}
#define MMQ_DP4A_TXS_Q8_0_16 tile_x_sizes{mmq_y*MMQ_TILE_NE_K*2 + mmq_y, mmq_y*MMQ_TILE_NE_K*4/QI8_0 + mmq_y/(QI8_0/4), 0}
#define MMQ_DP4A_TXS_Q8_1    tile_x_sizes{mmq_y*MMQ_TILE_NE_K*2 + mmq_y, mmq_y*MMQ_TILE_NE_K*2/QI8_1 + mmq_y/(QI8_1/2), 0}
#define MMQ_DP4A_TXS_Q2_K    tile_x_sizes{mmq_y*MMQ_TILE_NE_K*2 + mmq_y, mmq_y*MMQ_TILE_NE_K         + mmq_y,           0}
#define MMQ_DP4A_TXS_Q3_K    tile_x_sizes{mmq_y*MMQ_TILE_NE_K*2 + mmq_y, mmq_y,                                         mmq_y*MMQ_TILE_NE_K/8 + mmq_y/8}
#define MMQ_DP4A_TXS_Q4_K    tile_x_sizes{mmq_y*MMQ_TILE_NE_K   + mmq_y, mmq_y*MMQ_TILE_NE_K/QI4_K,                     mmq_y*MMQ_TILE_NE_K/8 + mmq_y/8}
#define MMQ_DP4A_TXS_Q5_K    tile_x_sizes{mmq_y*MMQ_TILE_NE_K*2 + mmq_y, mmq_y*MMQ_TILE_NE_K/QI5_K   + mmq_y/QI5_K,     mmq_y*MMQ_TILE_NE_K/8 + mmq_y/8}
#define MMQ_DP4A_TXS_Q6_K    tile_x_sizes{mmq_y*MMQ_TILE_NE_K*2 + mmq_y, mmq_y*MMQ_TILE_NE_K/QI6_K   + mmq_y/QI6_K,     mmq_y*MMQ_TILE_NE_K/8 + mmq_y/8}
#define MMQ_MMA_TILE_X_K_Q8_0  (2*MMQ_TILE_NE_K + 2*MMQ_TILE_NE_K/QI8_0                   + 4)
#define MMQ_MMA_TILE_X_K_FP4   (2*MMQ_TILE_NE_K + 8                                       + 4) // MXFP4 and NVFP4 Blackwell
#define MMQ_MMA_TILE_X_K_NVFP4 (2*MMQ_TILE_NE_K + MMQ_TILE_NE_K/2                         + 4) // NVFP4 Generic
#define MMQ_MMA_TILE_X_K_Q8_1  (2*MMQ_TILE_NE_K + 2*MMQ_TILE_NE_K/QI8_0                   + 4)
#define MMQ_MMA_TILE_X_K_Q2_K  (2*MMQ_TILE_NE_K + MMQ_TILE_NE_K                           + 4)
#define MMQ_MMA_TILE_X_K_Q3_K  (2*MMQ_TILE_NE_K + MMQ_TILE_NE_K/2                         + 4)
#define MMQ_MMA_TILE_X_K_Q6_K  (2*MMQ_TILE_NE_K + MMQ_TILE_NE_K/QI6_K   + MMQ_TILE_NE_K/8 + 7)
#define MMQ_TILE_Y_K     (MMQ_TILE_NE_K + MMQ_TILE_NE_K / QI8_1)
#define MMQ_TILE_Y_FP4_K MMQ_TILE_Y_K

using ::lie::hip_mmq::QK_FP4_MMQ;
using ::lie::hip_mmq::QFN_WMMA_MMQ_Y;
using ::lie::hip_mmq::QFN_WMMA_MMQ_NCW;
using ::lie::hip_mmq::load_tiles_mmq_t;
using ::lie::hip_mmq::vec_dot_mmq_t;
using ::lie::hip_mmq::mmq_write_back_t;
using ::lie::hip_mmq::mmq_q8_1_ds_layout;
using ::lie::hip_mmq::MMQ_Q8_1_DS_LAYOUT_D4;
using ::lie::hip_mmq::MMQ_Q8_1_DS_LAYOUT_DS4;
using ::lie::hip_mmq::MMQ_Q8_1_DS_LAYOUT_D2S6;
using ::lie::hip_mmq::block_q8_1_mmq;
using ::lie::hip_mmq::block_fp4_mmq;
using ::lie::hip_mmq::tile_x_sizes;
using ::lie::hip_mmq::mmq_type_traits;
using ::lie::hip_mmq::get_mmq_x_max_device;
using ::lie::hip_mmq::get_iter_k;
using ::lie::hip_mmq::get_mmq_y_device;
using ::lie::hip_mmq::mmq_get_dp4a_tile_x_sizes;
using ::lie::hip_mmq::mmq_get_mma_tile_x_k;
using ::lie::hip_mmq::mmq_get_granularity_device;
using ::lie::hip_mmq::mmq_get_ncw_device;
using ::lie::hip_mmq::mmq_get_nwarps_device;
using ::lie::hip_mmq::load_tiles_q1_0;
using ::lie::hip_mmq::load_tiles_q4_0;
using ::lie::hip_mmq::vec_dot_q4_0_q8_1_dp4a;
using ::lie::hip_mmq::load_tiles_q4_1;
using ::lie::hip_mmq::vec_dot_q4_1_q8_1_dp4a;
using ::lie::hip_mmq::load_tiles_q5_0;
using ::lie::hip_mmq::load_tiles_q5_1;
using ::lie::hip_mmq::load_tiles_q8_0;
using ::lie::hip_mmq::load_tiles_mxfp4;
using ::lie::hip_mmq::load_tiles_mxfp4_fp4;
using ::lie::hip_mmq::load_tiles_nvfp4;
using ::lie::hip_mmq::vec_dot_q8_0_q8_1_dp4a;
using ::lie::hip_mmq::vec_dot_q8_0_q8_1_mma;
using ::lie::hip_mmq::vec_dot_q8_1_q8_1_dp4a;
using ::lie::hip_mmq::vec_dot_q8_1_q8_1_mma;
using ::lie::hip_mmq::vec_dot_q8_0_16_q8_1_dp4a;
using ::lie::hip_mmq::vec_dot_q8_0_16_q8_1_mma;
using ::lie::hip_mmq::load_tiles_q2_K;
using ::lie::hip_mmq::load_tiles_q2_K_soa;
using ::lie::hip_mmq::vec_dot_q2_K_q8_1_dp4a;
using ::lie::hip_mmq::vec_dot_q2_K_q8_1_mma;
using ::lie::hip_mmq::load_tiles_q3_K;
using ::lie::hip_mmq::vec_dot_q3_K_q8_1_dp4a;
using ::lie::hip_mmq::unpack_scales_q45_K;
using ::lie::hip_mmq::load_tiles_q4_K;
using ::lie::hip_mmq::vec_dot_q4_K_q8_1_dp4a;
using ::lie::hip_mmq::load_tiles_q5_K;
using ::lie::hip_mmq::vec_dot_q5_K_q8_1_dp4a;
using ::lie::hip_mmq::load_tiles_q6_K;
using ::lie::hip_mmq::vec_dot_q6_K_q8_1_dp4a;
using ::lie::hip_mmq::vec_dot_q6_K_q8_1_mma;
using ::lie::hip_mmq::load_tiles_iq4_nl;
#if defined(__gfx1151__)
using ::lie::hip_mmq::iq2_xxs_apply_sign4;
#endif
using ::lie::hip_mmq::load_tiles_iq2_xxs;
using ::lie::hip_mmq::load_tiles_iq2_xxs_soa;
using ::lie::hip_mmq::load_tiles_iq2_xs;
using ::lie::hip_mmq::load_tiles_iq2_s;
using ::lie::hip_mmq::load_tiles_iq3_xxs;
using ::lie::hip_mmq::load_tiles_iq3_s;
using ::lie::hip_mmq::load_tiles_iq1_s;
using ::lie::hip_mmq::load_tiles_iq4_xs;
using ::lie::hip_mmq::mmq_write_back_dp4a;
using ::lie::hip_mmq::mmq_write_back_mma;
using ::lie::hip_mmq::mul_mat_q_process_tile;
using ::lie::hip_mmq::mul_mat_q;
using ::lie::hip_mmq::mul_mat_q_stream_k_fixup;

static mmq_q8_1_ds_layout mmq_get_q8_1_ds_layout(const ggml_type type_x) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
            return MMQ_Q8_1_DS_LAYOUT_DS4;
        case GGML_TYPE_Q5_0:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_Q5_1:
            return MMQ_Q8_1_DS_LAYOUT_DS4;
        case GGML_TYPE_Q8_0:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_MXFP4:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_NVFP4:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_Q2_K:
            return MMQ_Q8_1_DS_LAYOUT_D2S6;
        case GGML_TYPE_Q3_K:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
            return MMQ_Q8_1_DS_LAYOUT_DS4;
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        case GGML_TYPE_IQ1_S:
            return MMQ_Q8_1_DS_LAYOUT_DS4;
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
            return MMQ_Q8_1_DS_LAYOUT_D4;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

static int get_mmq_x_max_host(const int cc) {
    int base = amd_wmma_available(cc) ? 128 : 64;
    // RDNA 3.5 peaks at x=80 for the IQ2_XXS routed-MoE workload.
    if (base > 80) base = 80;
    // The width was swept against a real 4,096-token chunk: 24, 32 and 40 are
    // monotonically worse (397-412 tok/s), and 64, 96, 112 and 128 all tie 80
    // within noise, so the cap above is the whole story and needs no knob.
    return base;
}

static int get_mmq_y_host(const int cc) {
    return GGML_HIP_CC_IS_RDNA1(cc) ? 64 :
           (amd_wmma_available(cc) ? QFN_WMMA_MMQ_Y : 128);
}

static int mmq_get_granularity_host(const int mmq_x, const int cc) {
    if (amd_mfma_available(cc) || amd_wmma_available(cc)) {
        return mmq_x >= 128 ? 32 : 16;
    } else if (false) {
        return 16;
    } else {
        return 8;
    }
}

static int mmq_get_nwarps_host(const int cc, const int warp_size) {
    return amd_mfma_available(cc) ? 8 :
        (amd_wmma_available(cc) ? (QFN_WMMA_MMQ_Y/16)*QFN_WMMA_MMQ_NCW
                                : 256/warp_size);
}

