/* SPDX-License-Identifier: MIT
 * Copyright (c) 2025 Turboderp
 * Copyright (c) 2026 Synapse LIE contributors
 * Derived from Kyojin's selected KDA inter-off tile at9b43d671.
 * Adds staged intra-diagonal products and an in-kernel block-16 inverse;
 * no Torch binding or external runtime.
 */
#define BT 64
#define KD 128
#define NTH 256
#define KC 32
#define LDP (KC + 4)
#define NSC (KD / KC)

struct KdaFusedPrepShared {
    float sA[8][16][LDP];
    float sB[96][LDP];
};
struct KdaFusedSolveShared {
    float a[64][65];
    float b[64][65];
    float tmp[16][17];
};
union alignas(16) KdaFusedPrepUnion {
    KdaFusedPrepShared prep;
    KdaFusedSolveShared solve;
};

__device__ __forceinline__ float kio_bf2f(uint16_t b) { return __uint_as_float(((uint32_t)b) << 16); }
__device__ __forceinline__ uint16_t kio_f2bf(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x40);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

__global__ __launch_bounds__(NTH) void kda_intra_off_inverse_kernel(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const float* __restrict__ g,
    const uint16_t* __restrict__ beta, uint16_t* __restrict__ Aqk, float* __restrict__ Aoff,
    uint16_t* __restrict__ Akk, float scale, int T, int H, int HV)
{
    const int i_hv = blockIdx.x, i_t = blockIdx.y, i_b = blockIdx.z;
    const int i_h = i_hv / (HV / H);
    const long bos = (long)i_b * T;
    const int tc0 = i_t * BT;
    const long sk = (long)H * KD, sg = (long)HV * KD, sa = (long)HV * BT;
    q += (bos * H + i_h) * KD;
    k += (bos * H + i_h) * KD;
    g += (bos * HV + i_hv) * KD;
    Aqk += (bos * HV + i_hv) * BT;
    Aoff += (bos * HV + i_hv) * BT;
    Akk += (bos * HV + i_hv) * BT;
    beta += bos * HV + i_hv;

    __shared__ KdaFusedPrepUnion shared;
    float (*sA)[16][LDP] = shared.prep.sA; // six off-diagonal rows, then four diagonal Q/K pairs
    float (*sB)[LDP] = shared.prep.sB;     // off-diagonal key rows, then diagonal key rows
    const int tid = threadIdx.x;

    // one wave instruction reads whole rows: lane covers k = 4*lane .. +3, wave w rows w, w+8, ..
    const int lane = tid & 31, wv = tid >> 5;
    float4 G4[8]; uint2 K4[8], Q4[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int rr = tc0 + wv + 8 * i;
        const int rc = rr < T ? rr : T - 1;
        G4[i] = *(const float4*)&g[rc * sg + 4 * lane];
        K4[i] = *(const uint2*)&k[rc * sk + 4 * lane];
        Q4[i] = *(const uint2*)&q[rc * sk + 4 * lane];
    }
    float4 GNf[4];
#pragma unroll
    for (int I = 0; I <= 3; ++I) {
        const int rn = tc0 + 16 * I < T ? tc0 + 16 * I : T - 1;
        GNf[I] = *(const float4*)&g[rn * sg + 4 * lane];
    }
    const int x = tid >> 4, jj = tid & 15;
    // blocks: 0:(1,0) 1:(2,0) 2:(2,1) 3:(3,0) 4:(3,1) 5:(3,2)
    float aq[6], ak[6], aqd[4], akd[4];
#pragma unroll
    for (int b = 0; b < 6; ++b) { aq[b] = 0.f; ak[b] = 0.f; }
#pragma unroll
    for (int I = 0; I < 4; ++I) { aqd[I] = 0.f; akd[I] = 0.f; }

#pragma unroll
    for (int c = 0; c < NSC; ++c) {
        if ((lane >> 3) == c) {
            const int ko = (lane & 7) * 4;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rr = wv + 8 * i;
                const bool rvv = tc0 + rr < T;
                const float gq[4] = {G4[i].x, G4[i].y, G4[i].z, G4[i].w};
                const float kq[4] = {kio_bf2f(K4[i].x & 0xffff), kio_bf2f(K4[i].x >> 16), kio_bf2f(K4[i].y & 0xffff), kio_bf2f(K4[i].y >> 16)};
                const float qq[4] = {kio_bf2f(Q4[i].x & 0xffff), kio_bf2f(Q4[i].x >> 16), kio_bf2f(Q4[i].y & 0xffff), kio_bf2f(Q4[i].y >> 16)};
#pragma unroll
                for (int I = 1; I <= 3; ++I) {
                    if (tc0 + 16 * I < T && rr < 16 * I + 16) {
                        const float gn[4] = {GNf[I].x, GNf[I].y, GNf[I].z, GNf[I].w};
                        if (rr >= 16 * I) {
                            float4 va, vk;
                            float* pa = (float*)&va; float* pk = (float*)&vk;
#pragma unroll
                            for (int e = 0; e < 4; ++e) {
                                const float ex = rvv ? __builtin_amdgcn_exp2f(gq[e] - gn[e]) : 0.f;
                                pa[e] = qq[e] * ex; pk[e] = kq[e] * ex;
                            }
                            *(float4*)&sA[(I - 1) * 2][rr - 16 * I][ko] = va;
                            *(float4*)&sA[(I - 1) * 2 + 1][rr - 16 * I][ko] = vk;
                        } else {
                            const int ob = (I == 1) ? 0 : (I == 2 ? 16 : 48);
                            float4 vb; float* pb = (float*)&vb;
#pragma unroll
                            for (int e = 0; e < 4; ++e)
                                pb[e] = rvv ? kq[e] * __builtin_amdgcn_exp2f(gn[e] - gq[e]) : 0.f;
                            *(float4*)&sB[ob + rr][ko] = vb;
                        }
                    }
                }
            }
        }
        __syncthreads();
#pragma unroll 1
        for (int kk = 0; kk < KC; kk += 4) {
            float4 a[6], bb[6];
#pragma unroll
            for (int s = 0; s < 6; ++s) a[s] = *(const float4*)&sA[s][x][kk];
            bb[0] = *(const float4*)&sB[jj][kk];
            bb[1] = *(const float4*)&sB[16 + jj][kk];
            bb[2] = *(const float4*)&sB[32 + jj][kk];
            bb[3] = *(const float4*)&sB[48 + jj][kk];
            bb[4] = *(const float4*)&sB[64 + jj][kk];
            bb[5] = *(const float4*)&sB[80 + jj][kk];
            const int ai[6] = {0, 1, 1, 2, 2, 2};
#pragma unroll
            for (int b = 0; b < 6; ++b) {
                const float4 A = a[ai[b] * 2], Kx = a[ai[b] * 2 + 1], B = bb[b];
                float* Q = &aq[b]; float* Kp = &ak[b];
                *Q = __builtin_fmaf(A.x, B.x, *Q); *Q = __builtin_fmaf(A.y, B.y, *Q);
                *Q = __builtin_fmaf(A.z, B.z, *Q); *Q = __builtin_fmaf(A.w, B.w, *Q);
                *Kp = __builtin_fmaf(Kx.x, B.x, *Kp); *Kp = __builtin_fmaf(Kx.y, B.y, *Kp);
                *Kp = __builtin_fmaf(Kx.z, B.z, *Kp); *Kp = __builtin_fmaf(Kx.w, B.w, *Kp);
            }
        }

        /* The off-diagonal reads of sA/sB are complete. Reuse those same LDS
         * banks to stage all four diagonal tiles for this KC segment. Keeping
         * only one KC segment live avoids reading past LDP and preserves the
         * bounded shared-memory footprint. */
        __syncthreads();
        if ((lane >> 3) == c) {
            const int ko = (lane & 7) * 4;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int rr = wv + 8 * i;
                if (tc0 + rr >= T) continue;
                const float gg[4] = {G4[i].x, G4[i].y, G4[i].z, G4[i].w};
                const float kv[4] = {kio_bf2f(K4[i].x & 0xffff),
                    kio_bf2f(K4[i].x >> 16), kio_bf2f(K4[i].y & 0xffff),
                    kio_bf2f(K4[i].y >> 16)};
                const float qv[4] = {kio_bf2f(Q4[i].x & 0xffff),
                    kio_bf2f(Q4[i].x >> 16), kio_bf2f(Q4[i].y & 0xffff),
                    kio_bf2f(Q4[i].y >> 16)};
#pragma unroll
                for (int I = 0; I < 4; ++I) {
                    const int base = 16 * I;
                    if (rr < base || rr >= base + 16 || tc0 + base >= T) continue;
                    const float4 gn4 = GNf[I];
                    const float gn[4] = {gn4.x, gn4.y, gn4.z, gn4.w};
                    float4 left_q, left_k, right_k;
                    float* plq = (float*)&left_q;
                    float* plk = (float*)&left_k;
                    float* prk = (float*)&right_k;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float from_base = __builtin_amdgcn_exp2f(gg[e] - gn[e]);
                        const float to_base = __builtin_amdgcn_exp2f(gn[e] - gg[e]);
                        plq[e] = qv[e] * from_base;
                        plk[e] = kv[e] * from_base;
                        prk[e] = kv[e] * to_base;
                    }
                    const int local = rr - base;
                    *(float4*)&sA[I * 2][local][ko] = left_q;
                    *(float4*)&sA[I * 2 + 1][local][ko] = left_k;
                    *(float4*)&sB[I * 16 + local][ko] = right_k;
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (int I = 0; I < 4; ++I) {
#pragma unroll 1
            for (int kk = 0; kk < KC; kk += 4) {
                const float4 qi = *(const float4*)&sA[I * 2][x][kk];
                const float4 ki = *(const float4*)&sA[I * 2 + 1][x][kk];
                const float4 kj = *(const float4*)&sB[I * 16 + jj][kk];
                aqd[I] = __builtin_fmaf(qi.x,kj.x,aqd[I]);
                aqd[I] = __builtin_fmaf(qi.y,kj.y,aqd[I]);
                aqd[I] = __builtin_fmaf(qi.z,kj.z,aqd[I]);
                aqd[I] = __builtin_fmaf(qi.w,kj.w,aqd[I]);
                akd[I] = __builtin_fmaf(ki.x,kj.x,akd[I]);
                akd[I] = __builtin_fmaf(ki.y,kj.y,akd[I]);
                akd[I] = __builtin_fmaf(ki.z,kj.z,akd[I]);
                akd[I] = __builtin_fmaf(ki.w,kj.w,akd[I]);
            }
        }
        __syncthreads();
    }

    const int bI[6] = {1, 2, 2, 3, 3, 3}, bJ[6] = {0, 0, 1, 0, 1, 2};
#pragma unroll
    for (int b = 0; b < 6; ++b) {
        const int ro = tc0 + 16 * bI[b] + x;
        if (tc0 + 16 * bI[b] < T && ro < T) {
            Aqk[ro * sa + 16 * bJ[b] + jj] = kio_f2bf(aq[b] * scale);
            Aoff[ro * sa + 16 * bJ[b] + jj] = ak[b] * kio_bf2f(beta[(long)ro * HV]);
        }
    }

    /* Diagonal dots use q_i/k_i * exp2(g_i-g_block) on the left and
     * k_j * exp2(g_block-g_j) on the right, so the original exp2(g_i-g_j)
     * relation is preserved. Apply beta_i after the F32 dot as upstream. */
    for (int I = 0; I < 4; ++I) {
        const int ro = tc0 + 16 * I + x;
        if (ro < T) {
            const long out_row = (long)ro * sa;
            const int col = 16 * I + jj;
            Aqk[out_row + col] = kio_f2bf(jj <= x ? aqd[I] * scale : 0.f);
            Aoff[out_row + col] = jj < x ? akd[I] * kio_bf2f(beta[(long)ro * HV]) : 0.f;
        }
    }

    __syncthreads();
    const int count = min(BT, T - tc0);
    for (int at = tid; at < BT * BT; at += NTH) {
        const int i = at / BT, j = at % BT;
        const long src = (long)(tc0 + i) * sa + j;
        shared.solve.a[i][j] = i < count && j <= i ? Aoff[src] : 0.f;
        shared.solve.b[i][j] = 0.f;
    }
    __syncthreads();
    for (int row_i = 0; row_i < 16; ++row_i) {
        if (tid < 64) {
            const int block = tid / 16, col = tid % 16;
            const int i = block * 16 + row_i, j = block * 16 + col;
            float value = col == row_i ? 1.f : col < row_i ? -shared.solve.a[i][j] : 0.f;
            if (col < row_i)
                for (int n = col + 1; n < row_i; ++n)
                    value -= shared.solve.a[i][block * 16 + n] * shared.solve.b[block * 16 + n][j];
            shared.solve.b[i][j] = value;
        }
        __syncthreads();
    }
    const int solve_row = tid / 16, solve_col = tid % 16;
    for (int bi = 1; bi < 4; ++bi) for (int bj = 0; bj < bi; ++bj) {
        float value = 0.f;
        for (int bk = bj; bk < bi; ++bk) for (int n = 0; n < 16; ++n)
            value += shared.solve.a[bi * 16 + solve_row][bk * 16 + n] *
                     shared.solve.b[bk * 16 + n][bj * 16 + solve_col];
        shared.solve.tmp[solve_row][solve_col] = -value;
        __syncthreads();
        value = 0.f;
        for (int n = 0; n < 16; ++n)
            value += shared.solve.b[bi * 16 + solve_row][bi * 16 + n] *
                     shared.solve.tmp[n][solve_col];
        shared.solve.b[bi * 16 + solve_row][bj * 16 + solve_col] = value;
        __syncthreads();
    }
    for (int at = tid; at < count * BT; at += NTH) {
        const int i = at / BT, j = at % BT;
        const long dst = (long)(tc0 + i) * sa + j;
        Akk[dst] = kio_f2bf(shared.solve.b[i][j]);
    }
}

#undef BT
#undef KD
#undef NTH
#undef KC
#undef LDP
#undef NSC
