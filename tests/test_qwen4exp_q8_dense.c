/* SPDX-License-Identifier: MIT */
/* CUDA numeric check for the retained Spark Q8_0 MMA fallback tiles.
 * The default DS4 path has its independent double-dot/graph/guard fixture. */
#include "lie/cuda_q8_0_mm.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern lie_status lie_test_q8_0_mm_legacy_decode_enqueue(
    const lie_cuda_q8_0_mm_args *,lie_cuda_span,lie_error *);
extern lie_status lie_test_q8_0_mm_spark_enqueue(
    const lie_cuda_q8_0_mm_args *,lie_cuda_span,lie_error *);
extern cudaError_t lie_test_q8_signed_pairs(uint32_t *,void *);
static unsigned decode_comparisons,k32_comparisons,prefill_checks,decode_oracle_checks;
static unsigned k64_profile_checks,packed_profile_checks;
static uint32_t use_k64_profile,use_packed_profile;

enum { OUTPUTS = 67, Q8_BLOCK_BYTES = 34, ALL_K_BANDS = 4, FULL_SIGNED_Q8 = 5 };
typedef struct { void *data; size_t bytes; } allocation;

static int cuda_ok(cudaError_t status, const char *where) {
    if (status == cudaSuccess) return 1;
    fprintf(stderr, "%s: %s\n", where, cudaGetErrorString(status));
    return 0;
}

static int device_alloc(allocation *a, size_t bytes, const void *host) {
    a->bytes = bytes;
    if (!bytes) return host == NULL;
    if (!cuda_ok(cudaMalloc(&a->data, bytes), "cudaMalloc")) return 0;
    return !host || cuda_ok(cudaMemcpy(a->data, host, bytes,
                                       cudaMemcpyHostToDevice), "H2D");
}

static void device_free(allocation *a) {
    if (a->data) cudaFree(a->data);
    *a = (allocation){0};
}

static uint16_t bf16_from_int(int32_t value) {
    const float f = (float)value;
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    return (uint16_t)(bits >> 16u);
}

static uint16_t bf16_from_float(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    bits += UINT32_C(0x7fff) + ((bits >> 16u) & 1u);
    return (uint16_t)(bits >> 16u);
}

static float fp16_scale(uint16_t bits) {
    const uint32_t exponent = (bits >> 10u) & 31u;
    const uint32_t mantissa = bits & 1023u;
    if (!exponent) return ldexpf((float)mantissa, -24);
    return ldexpf(1.0f + (float)mantissa / 1024.0f, (int)exponent - 15);
}

static uint16_t scale_value(uint32_t output,uint32_t group,uint16_t fixed) {
    /* Native F16 scales that are not BF16-representable, varying independently
     * by output and group, distinguish group scaling from scaled-weight MMA. */
    return fixed?fixed:(uint16_t)(0x3155u+(output*37u+group*71u)%511u);
}

static float bf16_value(uint16_t bits) {
    const uint32_t wide=(uint32_t)bits<<16u;
    float value;memcpy(&value,&wide,sizeof(value));return value;
}

static int input_value(uint32_t row, uint32_t col) {
    return (int)((row * 3u + col * 7u) % 9u) - 4;
}

static int weight_value(uint32_t output, uint32_t col, uint32_t active_band) {
    if(active_band==FULL_SIGNED_Q8)return (int)((output*11u+col*3u)%256u)-128;
    if (active_band < ALL_K_BANDS && col % 64u / 16u != active_band) return 0;
    return (int)((output * 11u + col * 3u) % 15u) - 7;
}

static int run_case_offset(uint32_t rows, uint32_t output_f32, uint16_t scale_bits,
                    uint32_t k, uint32_t stride, uint32_t partial_loan,
                    uint32_t active_band, cudaStream_t stream,uint32_t phase_override,unsigned weight_offset) {
    const uint32_t mode=phase_override<=LIE_CUDA_QMM_PREFILL?phase_override:
        rows>128u?LIE_CUDA_QMM_PREFILL:LIE_CUDA_QMM_DECODE;
    allocation x = {0}, weights = {0}, output = {0}, partials = {0}, legacy = {0};
    allocation packed_codes={0},packed_scales={0};
    uint16_t *host_x = NULL;
    uint8_t *host_weights = NULL;
    void *host_output = NULL;
    int ok = 0;
    const uint32_t blocks = k / 32u;
    const size_t x_bytes = (size_t)rows * stride * sizeof(uint16_t);
    const size_t weight_row_bytes = (size_t)blocks * Q8_BLOCK_BYTES;
    const size_t weight_bytes = (size_t)OUTPUTS * weight_row_bytes;
    const size_t output_element_bytes = output_f32 ? sizeof(float) : sizeof(uint16_t);
    const size_t output_bytes = (size_t)rows * OUTPUTS * output_element_bytes;
    host_x = calloc(1u, x_bytes);
    host_weights = malloc(weight_bytes);
    host_output = malloc(output_bytes);
    if (!host_x || !host_weights || !host_output) goto done;

    for (uint32_t row = 0; row < rows; ++row)
        for (uint32_t col = 0; col < k; ++col)
            host_x[(size_t)row * stride + col] =
                bf16_from_int(input_value(row, col));

    for (uint32_t output_row = 0; output_row < OUTPUTS; ++output_row)
        for (uint32_t block = 0; block < blocks; ++block) {
            uint8_t *encoded = host_weights +
                (size_t)output_row * weight_row_bytes +
                (size_t)block * Q8_BLOCK_BYTES;
            const uint16_t scale=scale_value(output_row,block,scale_bits);
            encoded[0] = (uint8_t)scale;
            encoded[1] = (uint8_t)(scale >> 8u);
            int8_t *q = (int8_t *)(encoded + 2u);
            for (uint32_t lane = 0; lane < 32u; ++lane)
                q[lane] = (int8_t)weight_value(output_row, block * 32u + lane, active_band);
        }

    if (!device_alloc(&x, x_bytes, host_x) ||
        !device_alloc(&weights, weight_bytes+weight_offset, NULL) ||
        !cuda_ok(cudaMemcpy((uint8_t *)weights.data+weight_offset,host_weights,weight_bytes,
            cudaMemcpyHostToDevice),"original Q8 offset weights") ||
        !device_alloc(&output, output_bytes, NULL)) goto done;

    lie_cuda_q8_0_mm_args args = {
        .abi_version = LIE_CUDA_Q8_0_MM_ABI,
        .struct_bytes = sizeof(args),
        .m = rows,.mode=mode,
        .n = OUTPUTS,
        .k = k,
        .input_stride = stride,
        .output_f32 = output_f32,
        .stream = stream,
        .x = {x.data, x.bytes},
        .weights = {(uint8_t *)weights.data+weight_offset, weight_bytes},
        .output = {output.data, output.bytes}
    };
    if(use_packed_profile&&mode==LIE_CUDA_QMM_DECODE) {
        lie_cuda_q8_0_pack_sizes layout={0};
        lie_error pack_error={0};
        if(lie_cuda_q8_0_pack_plan(OUTPUTS,k,&layout,&pack_error)!=LIE_OK||
           !device_alloc(&packed_codes,(size_t)layout.code_bytes,NULL)||
           !device_alloc(&packed_scales,(size_t)layout.scale_bytes,NULL)||
           lie_cuda_q8_0_pack_enqueue(args.weights,OUTPUTS,k,
               (lie_cuda_span){packed_codes.data,packed_codes.bytes},
               (lie_cuda_span){packed_scales.data,packed_scales.bytes},
               stream,&pack_error)!=LIE_OK) {
            fprintf(stderr,"Q8_0 packed upload M=%u K=%u: %s\n",rows,k,pack_error.message);
            goto done;
        }
        args.packed_codes=(lie_cuda_span){packed_codes.data,packed_codes.bytes};
        args.packed_scales=(lie_cuda_span){packed_scales.data,packed_scales.bytes};
        uint8_t *host_codes=malloc(packed_codes.bytes);
        uint16_t *host_scales=malloc(packed_scales.bytes);
        int lossless=host_codes&&host_scales&&
            cuda_ok(cudaStreamSynchronize(stream),"complete packed upload")&&
            cuda_ok(cudaMemcpy(host_codes,packed_codes.data,packed_codes.bytes,
                cudaMemcpyDeviceToHost),"packed codes")&&
            cuda_ok(cudaMemcpy(host_scales,packed_scales.data,packed_scales.bytes,
                cudaMemcpyDeviceToHost),"packed scales");
        for(uint32_t group=0;group<blocks&&lossless;++group)
            for(uint32_t row=0;row<layout.padded_n&&lossless;++row) {
                const size_t at=(size_t)group*layout.padded_n+row;
                const uint8_t *source=row<OUTPUTS?
                    host_weights+(size_t)row*weight_row_bytes+(size_t)group*34u:NULL;
                /* Independent inverse of source [Ntile,Kgroup,Nwithin,Kwithin]. */
                const size_t code_at=lie_cuda_q8_0_pack_layout()==LIE_CUDA_Q8_PACK_SOURCE_TILE?
                    (size_t)(row/64u)*blocks*64u+(size_t)group*64u+row%64u:at;
                const uint8_t *code=host_codes+code_at*32u;
                uint16_t scale=0u;if(source)memcpy(&scale,source,2u);
                if(host_scales[at]!=scale||
                   (source?memcmp(code,source+2u,32u)!=0:
                    memcmp(code,(const uint8_t[32]){0},32u)!=0))lossless=0;
            }
        free(host_codes);free(host_scales);
        if(!lossless) {fputs("Packed Q8 planes changed source bytes\n",stderr);goto done;}
    }
    lie_cuda_q8_0_mm_sizes sizes = {0};
    lie_error error = {0};
    if (partial_loan) {
        uint64_t bytes = 0;
        uint32_t split_k = 0;
        const lie_status plan_status=use_k64_profile&&mode==LIE_CUDA_QMM_DECODE?
            lie_cuda_q8_0_mm_k64_decode_partial_bytes(rows,OUTPUTS,k,&bytes,
                &split_k,&error):lie_cuda_q8_0_mm_partial_bytes(rows,OUTPUTS,k,
                &bytes,&split_k,&error);
        if (plan_status!=LIE_OK||bytes > SIZE_MAX ||
            !device_alloc(&partials, (size_t)(bytes?bytes:4u), NULL)) {
            fprintf(stderr, "Q8_0 split-K scratch (M=%u K=%u): %s\n",
                    rows, k, error.message);
            goto done;
        }
        args.partials = (lie_cuda_span){partials.data, partials.bytes};
    }
    lie_status status = lie_cuda_q8_0_mm_validate(&args, &sizes, &error);
    if (status != LIE_OK) {
        fprintf(stderr, "Q8_0 validate (M=%u): %s\n", rows, error.message);
        goto done;
    }
    const uint32_t expected_rows_per_cta = mode==LIE_CUDA_QMM_DECODE&&(partial_loan||use_packed_profile)?
        (rows<=16u?16u:rows<=32u?32u:64u):rows>128u?128u:16u;
    if (sizes.rows_per_cta != expected_rows_per_cta) {
        fprintf(stderr, "Q8_0 tile mismatch (M=%u): got %u expected %u\n",
                rows, sizes.rows_per_cta, expected_rows_per_cta);
        goto done;
    }
    if(mode==LIE_CUDA_QMM_PREFILL&&partials.data&&
       !cuda_ok(cudaMemset(partials.data,0xa5,partials.bytes),"poison unused decode partials"))goto done;
    uint32_t expected_split=use_packed_profile&&!partial_loan?1u:sizes.split_k;
    if(use_k64_profile&&mode==LIE_CUDA_QMM_DECODE&&OUTPUTS>=64u) {
        uint64_t candidate_bytes=0u;uint32_t candidate_split=0u;
        if(lie_cuda_q8_0_mm_k64_decode_partial_bytes(rows,OUTPUTS,k,
            &candidate_bytes,&candidate_split,&error)!=LIE_OK)goto done;
        expected_split=candidate_split;
        if(!partial_loan&&expected_split>4u)expected_split=4u;
        status=lie_cuda_q8_0_mm_k64_decode_enqueue(&args,&error);
        if(status!=LIE_OK) {
            fprintf(stderr,"Q8_0 K64 enqueue (M=%u K=%u): %s\n",
                rows,k,error.message);
            goto done;
        }
    } else status = lie_test_q8_0_mm_spark_enqueue(&args, (lie_cuda_span){0}, &error);
    if (status != LIE_OK) {
        fprintf(stderr, "Q8_0 enqueue (M=%u): %s\n", rows, error.message);
        goto done;
    }
    if (!cuda_ok(cudaStreamSynchronize(stream), "synchronize Q8_0")) goto done;
    if (!cuda_ok(cudaMemcpy(host_output, output.data, output_bytes,
                            cudaMemcpyDeviceToHost), "D2H Q8_0")) goto done;

    if(mode==LIE_CUDA_QMM_PREFILL&&partials.data) {
        unsigned char *unused=malloc(partials.bytes);
        if(!unused)goto done;
        int untouched=cuda_ok(cudaMemcpy(unused,partials.data,partials.bytes,cudaMemcpyDeviceToHost),"unused partials");
        for(size_t i=0;i<partials.bytes&&untouched;++i)untouched=unused[i]==0xa5;
        free(unused);if(!untouched) {fputs("Prefill modified decode partial storage\n",stderr);goto done;}
    }
    for (uint32_t row = 0; row < rows; ++row)
        for (uint32_t output_row = 0; output_row < OUTPUTS; ++output_row) {
            float expected = 0.0f;
            const uint32_t per=blocks/expected_split;
            for(uint32_t slice=0;slice<expected_split;++slice) {
                float part=0.f;
                for(uint32_t g=slice*per;g<(slice+1u)*per;++g) {
                    const float scale=fp16_scale(scale_value(output_row,g,scale_bits));
                    float dot=0.f;
                    for(uint32_t v=0;v<32u;++v) {
                        const uint32_t col=g*32u+v;
                        const float q=(float)weight_value(output_row,col,active_band);
                        const float x=(float)input_value(row,col);
                        if(mode==LIE_CUDA_QMM_PREFILL)part=fmaf(x,bf16_value(bf16_from_float(q*scale)),part);
                        else dot+=x*q; /* Exact integer dot in this fixture. */
                    }
                    if(mode==LIE_CUDA_QMM_DECODE)part=fmaf(dot,scale,part);
                }
                expected+=part;
            }
            const size_t at = (size_t)row * OUTPUTS + output_row;
            if (output_f32) {
                const float actual = ((const float *)host_output)[at];
                const float tolerance = 0.002f + fabsf(expected) * 0.00002f;
                if (!isfinite(actual) || fabsf(actual - expected) > tolerance) {
                    fprintf(stderr,
                            "Q8_0 F32 mismatch M=%u K=%u stride=%u split=%u band=%u row=%u col=%u: %.9g != %.9g (tol %.6g)\n",
                            rows, k, stride, sizes.split_k, active_band,
                            row, output_row, actual, expected, tolerance);
                    goto done;
                }
            } else if (((const uint16_t *)host_output)[at] !=
                       bf16_from_float(expected)) {
                fprintf(stderr,
                        "Q8_0 BF16 mismatch M=%u row=%u col=%u\n",
                        rows, row, output_row);
                goto done;
            }
        }
    if(mode==LIE_CUDA_QMM_DECODE)++decode_oracle_checks;
    if(use_packed_profile&&mode==LIE_CUDA_QMM_DECODE)++packed_profile_checks;
    if(use_k64_profile&&mode==LIE_CUDA_QMM_DECODE&&OUTPUTS>=64u)
        ++k64_profile_checks;
    // The K64 baseline cannot represent odd K32 groups per cross-CTA slice.
    // Those cases remain independently checked by the group/slice oracle.
    if(mode==LIE_CUDA_QMM_DECODE&&!use_k64_profile&&!use_packed_profile&&
       !(sizes.split_k>1u&&partials.data&&(blocks/sizes.split_k)%2u)) {
        void *host_legacy=malloc(output_bytes);
        if(!host_legacy)goto done;
        if(!device_alloc(&legacy,output_bytes,NULL)) {free(host_legacy);goto done;}
        lie_cuda_q8_0_mm_args before=args;before.output=(lie_cuda_span){legacy.data,legacy.bytes};
        const int same=lie_test_q8_0_mm_legacy_decode_enqueue(&before,(lie_cuda_span){0},&error)==LIE_OK&&
            cuda_ok(cudaStreamSynchronize(stream),"complete legacy decode")&&
            cuda_ok(cudaMemcpy(host_legacy,legacy.data,output_bytes,cudaMemcpyDeviceToHost),"legacy decode output")&&
            memcmp(host_output,host_legacy,output_bytes)==0;
        free(host_legacy);
        if(!same) {fprintf(stderr,"K32/legacy decode differs M=%u K=%u stride=%u split=%u: %s\n",rows,k,stride,sizes.split_k,error.message);goto done;}
        ++decode_comparisons;
        if(partials.data||sizes.split_k==1u)++k32_comparisons;
    } else if(mode==LIE_CUDA_QMM_PREFILL)++prefill_checks;
    ok = 1;
done:
    device_free(&x);
    device_free(&weights);
    device_free(&output);
    device_free(&partials);
    device_free(&legacy);
    device_free(&packed_codes);
    device_free(&packed_scales);
    free(host_x);
    free(host_weights);
    free(host_output);
    return ok;
}

static int run_case(uint32_t rows,uint32_t output_f32,uint16_t scale_bits,
    uint32_t k,uint32_t stride,uint32_t partial_loan,uint32_t active_band,
    cudaStream_t stream,uint32_t phase_override) {
    return run_case_offset(rows,output_f32,scale_bits,k,stride,partial_loan,
        active_band,stream,phase_override,0u);
}

/* Exhaust all 256x256 byte pairs independently of the packed matrix codec.
 * Integer -> host F32 -> high16 is exact throughout signed-Q8 range. */
static int signed_pairs(cudaStream_t stream) {
    allocation out={0};uint32_t *host=malloc(65536u*sizeof(*host));
    int ok=host&&device_alloc(&out,65536u*sizeof(*host),NULL)&&
        cuda_ok(lie_test_q8_signed_pairs(out.data,stream),"signed Q8 pairs")&&
        cuda_ok(cudaStreamSynchronize(stream),"signed pair completion")&&
        cuda_ok(cudaMemcpy(host,out.data,out.bytes,cudaMemcpyDeviceToHost),"signed pairs D2H");
    for(unsigned i=0;i<65536u&&ok;++i) {
        const int lo=(i&255u)<128u?(int)(i&255u):(int)(i&255u)-256;
        const int hi=(i>>8u)<128u?(int)(i>>8u):(int)(i>>8u)-256;
        const uint32_t expected=bf16_from_int(lo)|((uint32_t)bf16_from_int(hi)<<16u);
        if(host[i]!=expected) {
            fprintf(stderr,"Signed Q8 pair %u differs: %08x != %08x\n",i,host[i],expected);
            ok=0;
        }
    }
    device_free(&out);free(host);return ok;
}

int main(void) {
    int devices = 0;
    cudaError_t status = cudaGetDeviceCount(&devices);
    if (status != cudaSuccess) {
        fprintf(stderr, "CUDA device query: %s\n", cudaGetErrorString(status));
        return 77;
    }
    if (!devices) return 77;

    cudaStream_t stream = NULL;
    if (!cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
                 "create stream")) return 1;
    const uint32_t rows[] = {1u, 4u, 15u, 16u, 17u, 33u, 129u, 257u};
    int ok = signed_pairs(stream);
    for (size_t i = 0; i < sizeof(rows) / sizeof(rows[0]) && ok; ++i) {
        const uint32_t output_f32 = (uint32_t)(i & 1u);
        ok = run_case(rows[i], output_f32, 0x3c00u,
            256u, 256u, 0u, ALL_K_BANDS, stream,UINT32_MAX);
    }
    if (ok) ok = run_case(129u, 1u, 0x3555u,
        256u, 256u, 0u, ALL_K_BANDS, stream,UINT32_MAX);
    for(uint32_t f32=0;f32<2u&&ok;++f32) {
        ok=run_case(17u,f32,0u,256u,256u,0u,FULL_SIGNED_Q8,stream,UINT32_MAX);
        if(ok)ok=run_case(17u,f32,0u,256u,257u,1u,FULL_SIGNED_Q8,stream,UINT32_MAX);
        if(ok)ok=run_case(129u,f32,0u,256u,256u,0u,FULL_SIGNED_Q8,stream,UINT32_MAX);
        if(ok)ok=run_case(257u,f32,0u,256u,257u,0u,FULL_SIGNED_Q8,stream,UINT32_MAX);
    }
    /* Isolate every K16 operand inside a K64 tile. Omitting any operand
     * cannot be hidden by cancellation with another quarter of the tile. */
    for (uint32_t band = 0u; band < ALL_K_BANDS && ok; ++band) {
        /* Two and four local K slices, asynchronous and odd-stride fallback. */
        for (uint32_t k = 128u; k <= 256u && ok; k *= 2u) {
            ok = run_case(1u, 1u, 0x3c00u, k, k, 0u, band, stream,UINT32_MAX);
            if (ok) ok = run_case(17u, 1u, 0x3c00u,
                k, k + 1u, 0u, band, stream,UINT32_MAX);
        }
        /* Caller-owned F32 partials select cross-CTA split-K on the same input. */
        if (ok) ok = run_case(1u, 1u, 0x3c00u,
            1024u, 1024u, 1u, band, stream,UINT32_MAX);
        if (ok) ok = run_case(17u, 0u, 0x3c00u,
            256u, 257u, 1u, band, stream,UINT32_MAX);
    }
    /* The last K32 block must be zero padded inside the synchronous K64 tile. */
    if (ok) ok = run_case(129u, 1u, 0x3c00u,
        96u, 97u, 0u, ALL_K_BANDS, stream,UINT32_MAX);
    for(uint32_t phase=0;phase<2u&&ok;++phase) {
        const uint32_t rows[]={1u,17u,129u};
        for(uint32_t i=0;i<3u&&ok;++i)
            ok=run_case(rows[i],1u,0u,256u,257u,1u,FULL_SIGNED_Q8,stream,phase);
    }
    for(unsigned f32=0;f32<2u&&ok;++f32) {
        ok=run_case(1u,f32,0u,32u,32u,0u,FULL_SIGNED_Q8,stream,LIE_CUDA_QMM_DECODE);
        if(ok)ok=run_case(17u,f32,0u,96u,97u,0u,FULL_SIGNED_Q8,stream,LIE_CUDA_QMM_DECODE);
        if(ok)ok=run_case(129u,f32,0u,256u,256u,1u,FULL_SIGNED_Q8,stream,LIE_CUDA_QMM_DECODE);
        if(ok)ok=run_case_offset(17u,f32,0u,96u,96u,0u,FULL_SIGNED_Q8,stream,LIE_CUDA_QMM_DECODE,2u);
        const unsigned source_rows[]={16u,17u,32u,33u,64u,65u,129u};
        for(unsigned r=0;r<7u&&ok;++r)
            ok=run_case(source_rows[r],f32,0u,2048u,2049u,1u,FULL_SIGNED_Q8,stream,LIE_CUDA_QMM_DECODE);
        if(ok)ok=run_case_offset(33u,f32,0u,2304u,2305u,1u,FULL_SIGNED_Q8,stream,LIE_CUDA_QMM_DECODE,2u);
    }
    /* Exercise the adapted DGX K64 path itself against the original-Q8
     * integer-dot/native-F16-scale oracle. Cover every row bucket, local and
     * caller-loaned split-K, odd-stride fallback, aligned async staging (which
     * still sees alternating 34-byte row alignment), and a two-byte base. */
    use_k64_profile=1u;
    const uint32_t k64_rows[]={1u,16u,17u,32u,33u,64u,65u,129u};
    for(unsigned f32=0;f32<2u&&ok;++f32)
        for(unsigned r=0;r<sizeof(k64_rows)/sizeof(k64_rows[0])&&ok;++r) {
            ok=run_case(k64_rows[r],f32,0u,2048u,2049u,0u,
                FULL_SIGNED_Q8,stream,LIE_CUDA_QMM_DECODE);
            if(ok)ok=run_case(k64_rows[r],f32,0u,2048u,2049u,1u,
                FULL_SIGNED_Q8,stream,LIE_CUDA_QMM_DECODE);
        }
    const uint32_t staged_k64_rows[]={1u,17u,33u};
    for(unsigned f32=0;f32<2u&&ok;++f32)
        for(unsigned r=0;r<sizeof(staged_k64_rows)/sizeof(staged_k64_rows[0])&&ok;++r) {
            ok=run_case(staged_k64_rows[r],f32,0u,2048u,2048u,0u,
                FULL_SIGNED_Q8,stream,LIE_CUDA_QMM_DECODE);
            if(ok)ok=run_case(staged_k64_rows[r],f32,0u,2048u,2048u,1u,
                FULL_SIGNED_Q8,stream,LIE_CUDA_QMM_DECODE);
        }
    if(ok)ok=run_case(17u,1u,0u,6144u,6145u,1u,FULL_SIGNED_Q8,
        stream,LIE_CUDA_QMM_DECODE);
    if(ok)ok=run_case(33u,1u,0u,6144u,6145u,0u,FULL_SIGNED_Q8,
        stream,LIE_CUDA_QMM_DECODE);
    if(ok)ok=run_case(17u,1u,0u,96u,97u,1u,FULL_SIGNED_Q8,
        stream,LIE_CUDA_QMM_DECODE);
    if(ok)ok=run_case_offset(33u,1u,0u,2304u,2305u,1u,
        FULL_SIGNED_Q8,stream,LIE_CUDA_QMM_DECODE,2u);
    use_k64_profile=0u;
    use_packed_profile=1u;
    const uint32_t packed_rows[]={1u,17u,33u,65u,129u};
    for(unsigned f32=0;f32<2u&&ok;++f32)
        for(unsigned r=0;r<sizeof(packed_rows)/sizeof(packed_rows[0])&&ok;++r) {
            ok=run_case_offset(packed_rows[r],f32,0u,2048u,2049u,1u,
                FULL_SIGNED_Q8,stream,LIE_CUDA_QMM_DECODE,2u);
            if(ok)ok=run_case(packed_rows[r],f32,0u,2048u,2048u,0u,
                FULL_SIGNED_Q8,stream,LIE_CUDA_QMM_DECODE);
        }
    if(ok)ok=run_case(17u,1u,0u,6144u,6144u,1u,FULL_SIGNED_Q8,
        stream,LIE_CUDA_QMM_DECODE);
    /* Paired stages must retain short-pipeline and odd-group fallback cases,
     * including strided activation loads and both output boundaries. */
    for(unsigned f32=0;f32<2u&&ok;++f32)
        for(unsigned width=32u;width<=96u&&ok;width+=32u)
            ok=run_case(1u,f32,0u,width,width+1u,0u,FULL_SIGNED_Q8,
                stream,LIE_CUDA_QMM_DECODE);
    use_packed_profile=0u;
    const int sync_ok = cuda_ok(cudaStreamSynchronize(stream), "final synchronize");
    const int destroy_ok = cuda_ok(cudaStreamDestroy(stream), "destroy stream");
    if(ok&&sync_ok&&destroy_ok)
        printf("{\"signed_pair_patterns\":65536,\"decode_oracle_checks\":%u,\"decode_comparisons\":%u,\"k32_decode_comparisons\":%u,\"k64_profile_checks\":%u,\"packed_profile_checks\":%u,\"prefill_checks\":%u,\"k32_stages\":4,\"source_row_tiles\":true,\"odd_k32_groups_per_slice\":true,\"two_byte_weight_base\":true,\"scope\":\"synthetic-original-q8-algorithms\",\"decode_group32_scaled_dot\":true,\"prefill_single_bf16_operand\":true,\"full_signed_q8\":true,\"varying_native_f16_scales\":true,\"ordered_split_k\":true}\n",decode_oracle_checks,decode_comparisons,k32_comparisons,k64_profile_checks,packed_profile_checks,prefill_checks);
    return ok && sync_ok && destroy_ok ? 0 : 1;
}
