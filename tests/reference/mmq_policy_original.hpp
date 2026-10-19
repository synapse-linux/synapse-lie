// SPDX-License-Identifier: MIT
// Retained original MMQ host policy. Device metadata is supplied by a recorder.
#include <cstdint>
#include <cstddef>
#include <climits>
#include <cstdio>
#include <stdexcept>
#include <type_traits>
namespace lie::mmq_reference {
#define __device__
#define __host__
#define MMQ_ITER_K 256
#define MMQ_TILE_NE_K 32
#define QI8_0 8
#define QI8_1 8
#define QI4_0 4
#define QI4_1 4
#define QI4_K 32
#define QI5_K 32
#define QI6_K 32
#define GGML_PAD(x,n) (((x)+(n)-1)/(n)*(n))
#define GGML_ASSERT(x) do{if(!(x))throw std::runtime_error("original assertion");}while(0)
#define GGML_ABORT(x) throw std::runtime_error(x)
#define fprintf(...) ((void)0)
#define GGML_HIP_CC_IS_RDNA1(cc) (((cc)&4)!=0)
#define HIP_SET_SHARED_MEMORY_LIMIT(kernel,bytes) ((void)(bytes))
inline bool amd_wmma_available(int cc){return (cc&1)!=0;}
inline bool amd_mfma_available(int cc){return (cc&2)!=0;}
inline constexpr int ggml_hip_get_physical_warp_size(){return 32;}
using half=uint16_t;
struct half2{uint16_t a,b;};
struct block_q8_1_mmq{uint32_t scales[4];int8_t qs[128];};
static_assert(sizeof(block_q8_1_mmq)==144);
enum ggml_type {
    GGML_TYPE_F32     = 0,
    GGML_TYPE_F16     = 1,
    GGML_TYPE_Q4_0    = 2,
    GGML_TYPE_Q4_1    = 3,
    // GGML_TYPE_Q4_2 / Q4_3 deprecated
    GGML_TYPE_Q5_0    = 6,
    GGML_TYPE_Q5_1    = 7,
    GGML_TYPE_Q8_0    = 8,
    GGML_TYPE_Q8_1    = 9,
    GGML_TYPE_Q2_K    = 10,
    GGML_TYPE_Q3_K    = 11,
    GGML_TYPE_Q4_K    = 12,
    GGML_TYPE_Q5_K    = 13,
    GGML_TYPE_Q6_K    = 14,
    GGML_TYPE_Q8_K    = 15,
    GGML_TYPE_IQ2_XXS = 16,
    GGML_TYPE_IQ2_XS  = 17,
    GGML_TYPE_IQ3_XXS = 18,
    GGML_TYPE_IQ1_S   = 19,
    GGML_TYPE_IQ4_NL  = 20,
    GGML_TYPE_IQ3_S   = 21,
    GGML_TYPE_IQ2_S   = 22,
    GGML_TYPE_IQ4_XS  = 23,
    GGML_TYPE_I8      = 24,
    GGML_TYPE_I16     = 25,
    GGML_TYPE_I32     = 26,
    GGML_TYPE_I64     = 27,
    GGML_TYPE_F64     = 28,
    GGML_TYPE_IQ1_M   = 29,
    GGML_TYPE_BF16    = 30,
    GGML_TYPE_MXFP4   = 39,
    GGML_TYPE_NVFP4   = 40,
    GGML_TYPE_Q1_0    = 41,
    GGML_TYPE_COUNT   = 42,
};
struct tile_x_sizes {
    int qs;
    int dm;
    int sc;
};

static int get_mmq_x_max_host(const int cc) {
    int base = amd_wmma_available(cc) ? 128 : 64;
    // RDNA 3.5 peaks at x=80 for the IQ2_XXS routed-MoE workload.
    if (base > 80) base = 80;
    // The width was swept against a real 4,096-token chunk: 24, 32 and 40 are
    // monotonically worse (397-412 tok/s), and 64, 96, 112 and 128 all tie 80
    // within noise, so the cap above is the whole story and needs no knob.
    return base;
}

static constexpr __device__ int get_mmq_x_max_device() {
#if defined(AMD_WMMA_AVAILABLE)
    return 128;
#else // defined(AMD_WMMA_AVAILABLE)

    return 64;
#endif // defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
}

inline constexpr int QFN_WMMA_MMQ_Y = 64;
static_assert(QFN_WMMA_MMQ_Y == 32 ||
              QFN_WMMA_MMQ_Y == 64 ||
              QFN_WMMA_MMQ_Y == 128,
              "RDNA WMMA MMQ Y must be 32, 64, or 128");

// Four-wave RDNA WMMA tiles cut the decoded-weight LDS footprint enough to
// admit more workgroups; MFMA devices retain their eight-wave tile. The
// compile-time override is only for controlled geometry sweeps.
static int get_mmq_y_host(const int cc) {
    return GGML_HIP_CC_IS_RDNA1(cc) ? 64 :
           (amd_wmma_available(cc) ? QFN_WMMA_MMQ_Y : 128);
}

static constexpr __device__ int get_iter_k([[maybe_unused]] const ggml_type type) {
    return MMQ_ITER_K;
}

static constexpr __device__ int get_mmq_y_device() {
#if defined(AMD_WMMA_AVAILABLE) || defined(RDNA1)
    return QFN_WMMA_MMQ_Y;
#else
    return 128;
#endif // defined(AMD_WMMA_AVAILABLE) || defined(RDNA1)
}

// Decouple shared memory tile sizes from WARP_SIZE to allow for different warp sizes.
// The K dimension of the tiles has either,
// 1*MMQ_TILE_NE_K==32 (always for TILE_Y_K) or 2*MMQ_TILE_NE_K==64 (typically for TILE_X_K),
// 32 bit elements for the quantized data (does not include scales).
// In other words, the size of the quantized data in the K dimension is a multiple of MMQ_TILE_NE_K.
// The final tile size in K direction is padded to avoid shared memory bank conflicts,
// in terms of 32 bit elements that means K % 2 == 1 for dp4a or K % 8 == 4 for mma.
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

static constexpr __host__ __device__ tile_x_sizes mmq_get_dp4a_tile_x_sizes(ggml_type type, int mmq_y) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return MMQ_DP4A_TXS_Q8_0;
        case GGML_TYPE_Q4_0:    return MMQ_DP4A_TXS_Q4_0;
        case GGML_TYPE_Q4_1:    return MMQ_DP4A_TXS_Q4_1;
        case GGML_TYPE_Q5_0:    return MMQ_DP4A_TXS_Q8_0;
        case GGML_TYPE_Q5_1:    return MMQ_DP4A_TXS_Q8_1;
        case GGML_TYPE_Q8_0:    return MMQ_DP4A_TXS_Q8_0;
        case GGML_TYPE_MXFP4:   return MMQ_DP4A_TXS_Q8_1;
        case GGML_TYPE_NVFP4:   return MMQ_DP4A_TXS_Q8_0_16;
        case GGML_TYPE_Q2_K:    return MMQ_DP4A_TXS_Q2_K;
        case GGML_TYPE_Q3_K:    return MMQ_DP4A_TXS_Q3_K;
        case GGML_TYPE_Q4_K:    return MMQ_DP4A_TXS_Q4_K;
        case GGML_TYPE_Q5_K:    return MMQ_DP4A_TXS_Q5_K;
        case GGML_TYPE_Q6_K:    return MMQ_DP4A_TXS_Q6_K;
        case GGML_TYPE_IQ2_XXS: return MMQ_DP4A_TXS_Q8_0;
        case GGML_TYPE_IQ2_XS:  return MMQ_DP4A_TXS_Q8_0_16;
        case GGML_TYPE_IQ2_S:   return MMQ_DP4A_TXS_Q8_0_16;
        case GGML_TYPE_IQ3_XXS: return MMQ_DP4A_TXS_Q8_0;
        case GGML_TYPE_IQ3_S:   return MMQ_DP4A_TXS_Q8_0;
        case GGML_TYPE_IQ1_S:   return MMQ_DP4A_TXS_Q8_0;
        case GGML_TYPE_IQ4_XS:  return MMQ_DP4A_TXS_Q8_0;
        case GGML_TYPE_IQ4_NL:  return MMQ_DP4A_TXS_Q8_0;
        default:                return tile_x_sizes{0, 0, 0};
    }
}

#define MMQ_MMA_TILE_X_K_Q8_0  (2*MMQ_TILE_NE_K + 2*MMQ_TILE_NE_K/QI8_0                   + 4)
#define MMQ_MMA_TILE_X_K_FP4   (2*MMQ_TILE_NE_K + 8                                       + 4) // MXFP4 and NVFP4 Blackwell
#define MMQ_MMA_TILE_X_K_NVFP4 (2*MMQ_TILE_NE_K + MMQ_TILE_NE_K/2                         + 4) // NVFP4 Generic
#define MMQ_MMA_TILE_X_K_Q8_1  (2*MMQ_TILE_NE_K + 2*MMQ_TILE_NE_K/QI8_0                   + 4)
#define MMQ_MMA_TILE_X_K_Q2_K  (2*MMQ_TILE_NE_K + MMQ_TILE_NE_K                           + 4)
#define MMQ_MMA_TILE_X_K_Q3_K  (2*MMQ_TILE_NE_K + MMQ_TILE_NE_K/2                         + 4)
#define MMQ_MMA_TILE_X_K_Q6_K  (2*MMQ_TILE_NE_K + MMQ_TILE_NE_K/QI6_K   + MMQ_TILE_NE_K/8 + 7)

static_assert(MMQ_MMA_TILE_X_K_Q8_0 % 8 == 4, "Wrong padding.");
static_assert(MMQ_MMA_TILE_X_K_Q8_1 % 8 == 4, "Wrong padding.");
static_assert(MMQ_MMA_TILE_X_K_Q2_K % 8 == 4, "Wrong padding.");
static_assert(MMQ_MMA_TILE_X_K_Q3_K % 8 == 4, "Wrong padding.");
static_assert(MMQ_MMA_TILE_X_K_Q6_K % 8 == 4, "Wrong padding.");
static_assert(MMQ_MMA_TILE_X_K_FP4  % 8 == 4, "Wrong padding.");
static_assert(MMQ_MMA_TILE_X_K_FP4 == MMQ_MMA_TILE_X_K_Q8_1, "Wrong tile size for MXFP4");
static_assert(MMQ_MMA_TILE_X_K_NVFP4 % 8 == 4, "Wrong padding.");


static constexpr __host__ __device__ int mmq_get_mma_tile_x_k(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return MMQ_MMA_TILE_X_K_Q8_0;
        case GGML_TYPE_Q4_0:    return MMQ_MMA_TILE_X_K_Q8_0;
        case GGML_TYPE_Q4_1:    return MMQ_MMA_TILE_X_K_Q8_1;
        case GGML_TYPE_Q5_0:    return MMQ_MMA_TILE_X_K_Q8_0;
        case GGML_TYPE_Q5_1:    return MMQ_MMA_TILE_X_K_Q8_1;
        case GGML_TYPE_Q8_0:    return MMQ_MMA_TILE_X_K_Q8_0;
        // tile sizes are the same for Q8_1 and FP4 for blackwell
        case GGML_TYPE_MXFP4:   return MMQ_MMA_TILE_X_K_Q8_1;
        case GGML_TYPE_NVFP4:   return MMQ_MMA_TILE_X_K_NVFP4;
        case GGML_TYPE_Q2_K:    return MMQ_MMA_TILE_X_K_Q2_K;
        case GGML_TYPE_Q3_K:    return MMQ_MMA_TILE_X_K_Q3_K;
        case GGML_TYPE_Q4_K:    return MMQ_MMA_TILE_X_K_Q8_1;
        case GGML_TYPE_Q5_K:    return MMQ_MMA_TILE_X_K_Q8_1;
        case GGML_TYPE_Q6_K:    return MMQ_MMA_TILE_X_K_Q6_K;
        case GGML_TYPE_IQ2_XXS: return MMQ_MMA_TILE_X_K_Q8_0;
        case GGML_TYPE_IQ2_XS:  return MMQ_MMA_TILE_X_K_Q3_K;
        case GGML_TYPE_IQ2_S:   return MMQ_MMA_TILE_X_K_Q3_K;
        case GGML_TYPE_IQ3_XXS: return MMQ_MMA_TILE_X_K_Q8_0;
        case GGML_TYPE_IQ3_S:   return MMQ_MMA_TILE_X_K_Q8_0;
        case GGML_TYPE_IQ1_S:   return MMQ_MMA_TILE_X_K_Q8_0;
        case GGML_TYPE_IQ4_XS:  return MMQ_MMA_TILE_X_K_Q8_0;
        case GGML_TYPE_IQ4_NL:  return MMQ_MMA_TILE_X_K_Q8_0;
        default:                return 0;
    }
}

// block_q8_1_mmq has (128 8-bit ints == 32 32-bit ints + 4 32-bit scales)
#define MMQ_TILE_Y_K     (MMQ_TILE_NE_K + MMQ_TILE_NE_K / QI8_1)
#define MMQ_TILE_Y_FP4_K MMQ_TILE_Y_K

static int mmq_get_granularity_host(const int mmq_x, const int cc) {
    if (amd_mfma_available(cc) || amd_wmma_available(cc)) {
        return mmq_x >= 128 ? 32 : 16;
    } else if (false) {
        return 16;
    } else {
        return 8;
    }
}

#if defined(AMD_MFMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE)
static constexpr __device__ int mmq_get_granularity_device(const int mmq_x) {
    return mmq_x >= 128 ? 32 : 16;
}
#else
static constexpr __device__ int mmq_get_granularity_device(const int /*mmq_x*/) {
    return 8;
}
#endif // AMD_MFMA_AVAILABLE

/* ds4: warps per workgroup along the column axis.
 *
 * Upstream decomposes the workgroup purely by rows: a warp owns
 * `mmq_y / nwarps` rows and must own at least the 16-row accumulator tile, so
 * `nwarps == mmq_y / 16`. Shared-memory use also scales with `mmq_y`, which
 * makes resident waves per CU -- `(65536 / LDS) * nwarps` -- invariant at eight
 * of the 32 the hardware offers, at every `mmq_y`. Counters put the routed
 * gate/up at 11% VALU and 5% LDS issue with a 31x stall factor, so what it is
 * short of is exactly those waves.
 *
 * This adds a second axis: `NCW` warps share a row group and split the column
 * tiles between them, so `nwarps == (mmq_y / 16) * NCW` at unchanged shared
 * memory. Each warp then accumulates `mmq_x / NCW` columns, so the register
 * footprint drops with it. The column tiles a warp owns are strided by NCW,
 * which requires mmq_x to be a multiple of `NCW * ntx * tile_C::J`; the host
 * selector below enforces that.
 *
 * NCW == 1 reproduces upstream exactly, and that is the default: the split
 * works and is gate-clean, but it **loses**. Measured 2026-09-03 at a
 * 4,096-token chunk, three interleaved rounds each: NCW 1 gives 406.94 / 429.48
 * / 422.49 tok/s and NCW 2 gives 367.93 / 350.56 / 346.34, an 18% regression
 * that a forced 96-column width does not recover (348.26 / 354.55). Doubling
 * resident waves per CU from eight to sixteen therefore does not help, which
 * falsifies wave starvation as the explanation for the stall: halving the
 * columns per warp also halves the matrix ops each A-fragment load feeds, and
 * that costs more than the extra waves recover. Kept because it is the one
 * structural lever left and this records that it was tried. */
inline constexpr int QFN_WMMA_MMQ_NCW = 1;
static_assert(QFN_WMMA_MMQ_NCW == 1 || QFN_WMMA_MMQ_NCW == 2 ||
              QFN_WMMA_MMQ_NCW == 4,
              "RDNA WMMA MMQ column-warp factor must be 1, 2, or 4");

static int mmq_get_nwarps_host(const int cc, const int warp_size) {
    return amd_mfma_available(cc) ? 8 :
        (amd_wmma_available(cc) ? (QFN_WMMA_MMQ_Y/16)*QFN_WMMA_MMQ_NCW
                                : 256/warp_size);
}

/* Non-1 only where mmq_get_nwarps_device() is boosted to match. */
static constexpr __device__ int mmq_get_ncw_device() {
#if defined(AMD_WMMA_AVAILABLE) && !defined(AMD_MFMA_AVAILABLE)
    return QFN_WMMA_MMQ_NCW;
#else
    return 1;
#endif
}

static constexpr __device__ int mmq_get_nwarps_device() {
#if defined(AMD_MFMA_AVAILABLE)
    return 8;
#elif defined(AMD_WMMA_AVAILABLE)
    return (QFN_WMMA_MMQ_Y/16)*QFN_WMMA_MMQ_NCW;
#else
    return 256/ggml_hip_get_physical_warp_size();
#endif // defined(AMD_MFMA_AVAILABLE)
}


template<ggml_type type>
static size_t mmq_get_nbytes_shared(
        const int mmq_x, const int mmq_y, const int cc,
        const int warp_size, const int nwarps) {
    const tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(type, mmq_y);
    const int mmq_tile_x_k = mmq_get_mma_tile_x_k(type);
    const size_t nbs_ids = mmq_x*sizeof(int);
    const size_t nbs_x = (amd_mfma_available(cc) || amd_wmma_available(cc))
        ? mmq_y*mmq_tile_x_k*sizeof(int)
        : txs.qs*sizeof(int) + txs.dm*sizeof(half2) + txs.sc*sizeof(int);
    const size_t nbs_y = mmq_x * (sizeof(block_q8_1_mmq));
    /* This kernel is not residency-starved, which is why nothing that trades
     * shared memory for waves has ever paid here. Padding this figure to lower
     * workgroups per CU -- the one measurement that isolates residency, since
     * the grid, tile shape and per-wave work stay identical -- gave 4 wgs/WGP
     * 453.6, 3 wgs 445.0-454.1 and 2 wgs 418.2 tok/s: halving residency costs
     * 7.8% and 4->3 is free. See docs/models/deepseek-v4-flash/BENCHMARKS.md. */
    return nbs_ids + nbs_x + GGML_PAD(nbs_y, nwarps*warp_size*sizeof(int));
}
struct Info {int cc,nsm,warp_size;size_t smpbo;};
struct Infos {Info devices[1];};
inline Infos infos;
inline int ggml_hip_get_device(){return 0;}
inline const Infos& ggml_hip_info(){return infos;}
struct ggml_backend_hip_context{};
using hipStream_t=void*;
struct mmq_args {
    const char * x; ggml_type type_x; const int * y; const int32_t * ids_dst; const int32_t * expert_bounds; float * dst;
    int64_t ncols_x; int64_t nrows_x; int64_t ncols_dst; int64_t stride_row_x; int64_t ncols_y; int64_t nrows_dst;
    int64_t nchannels_x; int64_t nchannels_y; int64_t stride_channel_x; int64_t stride_channel_y; int64_t stride_channel_dst;
    int64_t nsamples_x; int64_t nsamples_y; int64_t stride_sample_x; int64_t stride_sample_y; int64_t stride_sample_dst;
    bool use_stream_k; int64_t ncols_max;
    // ds4 (P4 Inc3): optional aligned-SoA weight artifact.  When x_soa is
    // non-null (Q2_K / IQ2_XXS only) the kernel loads tiles from it and x is
    // ignored; soa_blocks = pair count (Q2_K) or block count (IQ2_XXS).
    // Trailing fields so existing aggregate initializers value-init them.
    const char * x_soa; int64_t soa_blocks;
    // Optional non-stream-K MoE epilogue. The up MMQ result remains in a
    // register while gate, router weight, and weighted SwiGLU are consumed.
    const float * epilogue_gate;
    const float * epilogue_weights;
    float * epilogue_mid;
    half * epilogue_mid_h;
    float epilogue_clamp;
    // Dense Q8 can fold its non-finite contract into final MMQ write-back.
    // This is false for routed and stream-K paths.
    bool sanitize_output;
    // ds4: real upper bound on one expert's bucket, when the caller knows it.
    // ncols_max still selects mmq_x (so the tile shape and its specializations
    // stay tied to the chunk width), while this bounds only the column-tile
    // grid dimension. Zero means "unknown", i.e. fall back to ncols_max.
    int64_t ncols_grid_max;
    // ds4: column-tile width the caller wants, when it knows the whole bucket
    // distribution and not just its maximum. The default rule picks the widest
    // tile that minimizes the tile count for `ncols_max`, which is right for a
    // dense column range but wrong for a routed one: a 512-token chunk spreads
    // 3,072 (row, expert) pairs over 256 buckets, so the mean bucket is twelve
    // rows and an 80-column tile spends most of its matrix-core issue on
    // padding. Zero keeps the default rule. See qfn_mmq_set_routed_tile_cols.
    int mmq_x_request;
};
inline int selected=0;
template<ggml_type type,int x>void launch_mul_mat_q(ggml_backend_hip_context&,const struct mmq_args&,hipStream_t){selected=x;}
template <ggml_type type>
void mul_mat_q_case(ggml_backend_hip_context & ctx, const mmq_args & args, hipStream_t stream) {
    const int    id     = ggml_hip_get_device();
    const int    cc     = ggml_hip_info().devices[id].cc;
    const size_t smpbo  = ggml_hip_info().devices[id].smpbo;
    const int warp_size = ggml_hip_info().devices[id].warp_size;
    const int nwarps    = mmq_get_nwarps_host(cc, warp_size);

    const int mmq_x_max = get_mmq_x_max_host(cc);
    const int mmq_y = get_mmq_y_host(cc);

    int mmq_x_best  = 0;
    int ntiles_x_best = INT_MAX;

    /* ds4: with a column split a warp owns every ncw-th column tile, so the
     * width has to divide ncw * granularity. See QFN_WMMA_MMQ_NCW. */
    const int ncw = (amd_wmma_available(cc) && !amd_mfma_available(cc))
            ? QFN_WMMA_MMQ_NCW : 1;
    const auto mmq_x_usable = [&](const int mmq_x) {
        const int granularity = mmq_get_granularity_host(mmq_x, cc);
        return mmq_x > 0 && mmq_x <= mmq_x_max &&
               mmq_x % (granularity * ncw) == 0 &&
               mmq_get_nbytes_shared<type>(mmq_x, mmq_y, cc, warp_size,
                                           nwarps) <= smpbo;
    };

    /* ds4: a caller that knows the whole routed bucket distribution asks for a
     * width directly; see mmq_args::mmq_x_request. */
    const bool requested =
            args.mmq_x_request > 0 && mmq_x_usable(args.mmq_x_request);
    if (requested) {
        mmq_x_best = args.mmq_x_request;
    }

    for (int mmq_x = 8; !requested && mmq_x <= mmq_x_max && ntiles_x_best > 1;
         mmq_x += 8) {
        if (!mmq_x_usable(mmq_x)) {
            continue;
        }

        const int ntiles_x = (args.ncols_max + mmq_x - 1) / mmq_x;

        if (ntiles_x < ntiles_x_best) {
            mmq_x_best = mmq_x;
            ntiles_x_best = ntiles_x;
        }
    }

    switch (mmq_x_best) {
        case   8:
            launch_mul_mat_q<type,   8>(ctx, args, stream);
            break;
        case  16:
            launch_mul_mat_q<type,  16>(ctx, args, stream);
            break;
        case  24:
            launch_mul_mat_q<type,  24>(ctx, args, stream);
            break;
        case  32:
            launch_mul_mat_q<type,  32>(ctx, args, stream);
            break;
        case  40:
            launch_mul_mat_q<type,  40>(ctx, args, stream);
            break;
        case  48:
            launch_mul_mat_q<type,  48>(ctx, args, stream);
            break;
        case  56:
            launch_mul_mat_q<type,  56>(ctx, args, stream);
            break;
        case  64:
            launch_mul_mat_q<type,  64>(ctx, args, stream);
            break;
        case  72:
            launch_mul_mat_q<type,  72>(ctx, args, stream);
            break;
        case  80:
            launch_mul_mat_q<type,  80>(ctx, args, stream);
            break;
        case  88:
            launch_mul_mat_q<type,  88>(ctx, args, stream);
            break;
        case  96:
            launch_mul_mat_q<type,  96>(ctx, args, stream);
            break;
        case 104:
            launch_mul_mat_q<type, 104>(ctx, args, stream);
            break;
        case 112:
            launch_mul_mat_q<type, 112>(ctx, args, stream);
            break;
        case 120:
            launch_mul_mat_q<type, 120>(ctx, args, stream);
            break;
        case 128:
            launch_mul_mat_q<type, 128>(ctx, args, stream);
            break;
        default:
            fprintf(stderr, "mmq_x_best=%d\n", mmq_x_best);
            GGML_ABORT("fatal error");
            break;
    }
}
static lie_mmq_device mmq_policy_device(int cc, int nsm, int warp_size, size_t shared) {
    return {static_cast<uint32_t>(warp_size), static_cast<uint32_t>(nsm),
            QFN_WMMA_MMQ_Y, QFN_WMMA_MMQ_NCW, shared,
            amd_wmma_available(cc), amd_mfma_available(cc),
            bool(GGML_HIP_CC_IS_RDNA1(cc))};
}
template <ggml_type type>
void actual_mul_mat_q_case(ggml_backend_hip_context & ctx, const mmq_args & args, hipStream_t stream) {
    const int    id     = ggml_hip_get_device();
    const int    cc     = ggml_hip_info().devices[id].cc;
    const size_t smpbo  = ggml_hip_info().devices[id].smpbo;
    const int warp_size = ggml_hip_info().devices[id].warp_size;
    const auto device = mmq_policy_device(cc, ggml_hip_info().devices[id].nsm,
                                           warp_size, smpbo);
    lie_mmq_tile_plan plan{};
    int mmq_x_best = 0;
    if (lie_mmq_tile_select(static_cast<uint32_t>(type), args.ncols_max,
                            args.mmq_x_request, &device, &plan))
        mmq_x_best = plan.columns;

    switch (mmq_x_best) {
        case   8:
            launch_mul_mat_q<type,   8>(ctx, args, stream);
            break;
        case  16:
            launch_mul_mat_q<type,  16>(ctx, args, stream);
            break;
        case  24:
            launch_mul_mat_q<type,  24>(ctx, args, stream);
            break;
        case  32:
            launch_mul_mat_q<type,  32>(ctx, args, stream);
            break;
        case  40:
            launch_mul_mat_q<type,  40>(ctx, args, stream);
            break;
        case  48:
            launch_mul_mat_q<type,  48>(ctx, args, stream);
            break;
        case  56:
            launch_mul_mat_q<type,  56>(ctx, args, stream);
            break;
        case  64:
            launch_mul_mat_q<type,  64>(ctx, args, stream);
            break;
        case  72:
            launch_mul_mat_q<type,  72>(ctx, args, stream);
            break;
        case  80:
            launch_mul_mat_q<type,  80>(ctx, args, stream);
            break;
        case  88:
            launch_mul_mat_q<type,  88>(ctx, args, stream);
            break;
        case  96:
            launch_mul_mat_q<type,  96>(ctx, args, stream);
            break;
        case 104:
            launch_mul_mat_q<type, 104>(ctx, args, stream);
            break;
        case 112:
            launch_mul_mat_q<type, 112>(ctx, args, stream);
            break;
        case 120:
            launch_mul_mat_q<type, 120>(ctx, args, stream);
            break;
        case 128:
            launch_mul_mat_q<type, 128>(ctx, args, stream);
            break;
        default:
            fprintf(stderr, "mmq_x_best=%d\n", mmq_x_best);
            GGML_ABORT("fatal error");
            break;
    }
}
static size_t shared_original(ggml_type type,
        const int mmq_x, const int mmq_y, const int cc,
        const int warp_size, const int nwarps) {
    const tile_x_sizes txs = mmq_get_dp4a_tile_x_sizes(type, mmq_y);
    const int mmq_tile_x_k = mmq_get_mma_tile_x_k(type);
    const size_t nbs_ids = mmq_x*sizeof(int);
    const size_t nbs_x = (amd_mfma_available(cc) || amd_wmma_available(cc))
        ? mmq_y*mmq_tile_x_k*sizeof(int)
        : txs.qs*sizeof(int) + txs.dm*sizeof(half2) + txs.sc*sizeof(int);
    const size_t nbs_y = mmq_x * (sizeof(block_q8_1_mmq));
    /* This kernel is not residency-starved, which is why nothing that trades
     * shared memory for waves has ever paid here. Padding this figure to lower
     * workgroups per CU -- the one measurement that isolates residency, since
     * the grid, tile shape and per-wave work stay identical -- gave 4 wgs/WGP
     * 453.6, 3 wgs 445.0-454.1 and 2 wgs 418.2 tok/s: halving residency costs
     * 7.8% and 4->3 is free. See docs/models/deepseek-v4-flash/BENCHMARKS.md. */
    return nbs_ids + nbs_x + GGML_PAD(nbs_y, nwarps*warp_size*sizeof(int));
}
struct dim3 {uint32_t x,y,z;dim3(uint32_t a=1,uint32_t b=1,uint32_t c=1):x(a),y(b),z(c){}};
struct uint3 {uint32_t x,y,z;};
inline uint3 init_fastdiv_values(uint64_t d){return {0,0,static_cast<uint32_t>(d)};}
inline lie_mmq_grid_plan geometry_original(const mmq_args& args,int mmq_x,int weight_blocks) {
 const int type=8;
 (void)type;
    const int id = ggml_hip_get_device();
    const int cc = ggml_hip_info().devices[id].cc;
    const int nsm = ggml_hip_info().devices[id].nsm;
    const int warp_size = ggml_hip_info().devices[id].warp_size;
    const int nwarps = mmq_get_nwarps_host(cc, warp_size);
    const int mmq_y = get_mmq_y_host(cc);

    const dim3 block_dims(warp_size, nwarps, 1);

    const int nbytes_shared = shared_original(args.type_x,
        mmq_x, mmq_y, cc, warp_size, nwarps);

    HIP_SET_SHARED_MEMORY_LIMIT((mul_mat_q<type, mmq_x, false, false>), nbytes_shared);
    HIP_SET_SHARED_MEMORY_LIMIT((mul_mat_q<type, mmq_x,  true, false>), nbytes_shared);
    if constexpr (type == GGML_TYPE_Q8_0) {
        HIP_SET_SHARED_MEMORY_LIMIT((mul_mat_q<type, mmq_x, false, true>), nbytes_shared);
        HIP_SET_SHARED_MEMORY_LIMIT((mul_mat_q<type, mmq_x,  true, true>), nbytes_shared);
    }

    const int nty  = (args.nrows_x   + mmq_y - 1) / mmq_y;
    /* ds4: see mmq_args::ncols_grid_max -- the routed path knows the largest
     * expert bucket, and every column tile past it exits immediately while
     * still reserving the full shared-memory tile. */
    const int64_t ncols_grid =
        args.ncols_grid_max > 0 && args.ncols_grid_max < args.ncols_max
            ? args.ncols_grid_max
            : args.ncols_max;
    const int ntx  = (ncols_grid + mmq_x - 1) / mmq_x;
    const int ntzw = args.nchannels_y * args.nsamples_y;
    const dim3 block_nums_xy_tiling(nty, ntx, ntzw);

    GGML_ASSERT(args.nchannels_y % args.nchannels_x == 0);
    GGML_ASSERT(args.nsamples_y  % args.nsamples_x  == 0);
    const int channel_ratio = args.nchannels_y / args.nchannels_x;
    const int sample_ratio  = args.nsamples_y  / args.nsamples_x;

    const uint3 blocks_per_ne00_fd = init_fastdiv_values(weight_blocks);
    const uint3 ntx_fd             = init_fastdiv_values(ntx);
    const uint3 nchannels_y_fd     = init_fastdiv_values(args.nchannels_y);
    const uint3 nsamples_y_fd      = init_fastdiv_values(args.nsamples_y);
    const uint3 channel_ratio_fd   = init_fastdiv_values(channel_ratio);
    const uint3 sample_ratio_fd    = init_fastdiv_values(sample_ratio);

    GGML_ASSERT(!args.epilogue_mid || !args.use_stream_k);
 lie_mmq_grid_plan p{};
 p.tiled={block_nums_xy_tiling.x,block_nums_xy_tiling.y,block_nums_xy_tiling.z,block_dims.x*block_dims.y};
 p.block_x=block_dims.x;p.block_y=block_dims.y;
 p.channel_ratio=channel_ratio;p.sample_ratio=sample_ratio;p.column_tiles=ntx;
 p.need_row_check=args.nrows_x%mmq_y!=0;
 (void)nbytes_shared;(void)ntx_fd;(void)nchannels_y_fd;(void)nsamples_y_fd;(void)channel_ratio_fd;(void)sample_ratio_fd;
 if(!args.use_stream_k)return p;
    const int ntiles_dst = ntx * nty * ntzw;
    const int tiles_nwaves = (ntiles_dst + nsm - 1) / nsm;
    const int tiles_efficiency_percent = 100 * ntiles_dst / (nsm*tiles_nwaves);
    const dim3 block_nums_stream_k(nsm, 1, 1);

    GGML_ASSERT(ntiles_dst * blocks_per_ne00_fd.z < (1 << 30)); // Assert that variable kbc will not overflow.

    const bool fixup_needed = ntiles_dst % block_nums_stream_k.x != 0;


 p.stream={block_nums_stream_k.x,1,1,block_dims.x*block_dims.y};
 p.fixup={block_nums_stream_k.x,static_cast<uint32_t>(mmq_y/warp_size),1,block_dims.x*(block_dims.y/2)};
 p.fixup_block_y=block_dims.y/2;p.fixup_needed=fixup_needed;
 if(fixup_needed){p.fixup_floats=block_nums_stream_k.x*mmq_x*mmq_y;p.fixup_bytes=size_t(block_nums_stream_k.x)*mmq_x*mmq_y*sizeof(float);}
 (void)tiles_nwaves;(void)tiles_efficiency_percent;
 return p;
}
#undef __device__
#undef __host__
#undef GGML_PAD
#undef GGML_ASSERT
#undef GGML_ABORT
#undef fprintf
#undef GGML_HIP_CC_IS_RDNA1
#undef HIP_SET_SHARED_MEMORY_LIMIT
}
