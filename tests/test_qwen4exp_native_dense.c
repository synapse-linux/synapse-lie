/* SPDX-License-Identifier: MIT */
/* Synthetic CUDA parity fixture for original F16/F32 wide and narrow projections. */
#include "lie/cuda_qwen4exp_scalar_mm.h"
#include "lie/gguf.h"
#include <cuda_runtime_api.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern lie_status lie_test_native_mm_legacy_narrow_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *,lie_error *);
extern lie_status lie_test_native_mm_padded_n4_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *,lie_error *);
extern lie_status lie_test_native_mm_n4_split8_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *,lie_error *);
extern lie_status lie_test_native_mm_n4_rowcta_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *,lie_error *);
extern lie_status lie_test_ds4_n4_f32_input_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *,const float *,lie_error *);

static int cuda_ok(cudaError_t status, const char *where) {
    if (status == cudaSuccess) return 1;
    fprintf(stderr, "%s: %s\n", where, cudaGetErrorString(status));
    return 0;
}
static uint16_t bf16(float value) {
    uint32_t bits; memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16u) & 1u);
    return (uint16_t)(bits >> 16u);
}
static float from_bf16(uint16_t value) {
    uint32_t bits = (uint32_t)value << 16u;
    float result; memcpy(&result, &bits, sizeof(result)); return result;
}
static float from_f16(uint16_t value) {
    const uint32_t exp = (value >> 10u) & 31u, mantissa = value & 1023u;
    const float f = exp ? ldexpf(1.f + (float)mantissa / 1024.f, (int)exp - 15) :
                         ldexpf((float)mantissa, -24);
    return value & 0x8000u ? -f : f;
}
static float input(uint32_t row, uint32_t col, uint32_t special) {
    if (special) return col ? 0.f : ldexpf(1.f, special == 1u ? 120 : -120);
    return (float)((int)((row * 3u + col * 7u) % 9u) - 4) * .25f;
}

static int run_case(uint32_t rows, uint32_t outputs, uint32_t k,
    uint32_t stride, uint32_t type, uint32_t use_partials,
    uint32_t output_f32, uint32_t special, cudaStream_t stream) {
    void *dx = NULL, *dw = NULL, *dy = NULL, *dp = NULL, *ds4_x = NULL;
    void *hw = NULL, *hy = NULL;
    void *candidate_output = NULL;
    float *reference = NULL;
    uint16_t *hx = NULL;
    lie_error e = {0};
    lie_cuda_qwen4exp_scalar_mm_sizes sizes;
    uint64_t partial_bytes = 0u;
    uint32_t split = 0u;
    int ok = 0;
    const size_t x_bytes = ((size_t)(rows - 1u) * stride + k) * 2u;
    const size_t w_bytes = (size_t)outputs * k * (type == LIE_GGUF_F32 ? 4u : 2u);
    const size_t y_bytes = (size_t)rows * outputs * (output_f32 ? 4u : 2u);
    const uint32_t reference_rows = special ? 1u : (rows < 9u ? rows : 9u);
    hx = calloc(1u, x_bytes); hw = malloc(w_bytes); hy = malloc(y_bytes);
    reference = calloc((size_t)reference_rows * outputs, sizeof(*reference));
    if (!hx || !hw || !hy || !reference) goto done;
    for (uint32_t row = 0; row < rows; ++row)
        for (uint32_t col = 0; col < k; ++col)
            hx[(size_t)row * stride + col] = bf16(input(row, col, special));
    for (uint32_t row = 0; row < outputs; ++row)
        for (uint32_t col = 0; col < k; ++col) {
            const size_t at = (size_t)row * k + col;
            if (type == LIE_GGUF_F32) {
                float value = fmaf((float)((int)((row * 5u + col * 11u) % 17u) - 8),
                    .333333343f, .10000000149f);
                if (special) value = col ? 0.f : (special == 1u ? ldexpf(1.f, -140) : FLT_MAX);
                ((float *)hw)[at] = value;
            } else {
                const uint16_t magnitude = (uint16_t)(0x3555u + (row + col) % 127u);
                ((uint16_t *)hw)[at] = (uint16_t)(magnitude | ((row + col) % 2u ? 0x8000u : 0u));
            }
        }
    if (!cuda_ok(cudaMalloc(&dx, x_bytes), "x allocation") ||
        !cuda_ok(cudaMalloc(&dw, w_bytes), "weight allocation") ||
        !cuda_ok(cudaMalloc(&dy, y_bytes), "output allocation")) goto done;
    if (use_partials) {
        if (lie_cuda_qwen4exp_scalar_mm_partial_bytes(rows, outputs, k,
            &partial_bytes, &split, &e) != LIE_OK) goto done;
        if (partial_bytes && !cuda_ok(cudaMalloc(&dp, (size_t)partial_bytes), "partial allocation")) goto done;
    }
    if (!cuda_ok(cudaMemcpy(dx, hx, x_bytes, cudaMemcpyHostToDevice), "input upload") ||
        !cuda_ok(cudaMemcpy(dw, hw, w_bytes, cudaMemcpyHostToDevice), "weight upload")) goto done;
    lie_cuda_qwen4exp_scalar_mm_args a = {
        .abi_version = LIE_CUDA_QWEN4EXP_SCALAR_MM_ABI, .struct_bytes = sizeof(a),
        .m = rows, .n = outputs, .k = k, .input_stride = stride,
        .weight_type = type, .output_f32 = output_f32, .stream = stream,
        .x = {dx, x_bytes}, .weights = {dw, w_bytes}, .output = {dy, y_bytes},
        .partials = {dp, partial_bytes}
    };
    if (lie_cuda_qwen4exp_scalar_mm_validate(&a, &sizes, &e) != LIE_OK ||
        ((outputs==4u&&k==10240u)?lie_test_native_mm_padded_n4_enqueue(&a,&e):
            lie_cuda_qwen4exp_scalar_mm_enqueue(&a, &e)) != LIE_OK) {
        fprintf(stderr, "native projection M=%u N=%u type=%u: %s\n", rows, outputs, type, e.message);
        goto done;
    }
    if (!cuda_ok(cudaStreamSynchronize(stream), "projection completion") ||
        !cuda_ok(cudaMemcpy(hy, dy, y_bytes, cudaMemcpyDeviceToHost), "output download")) goto done;
    // Synthetic input repeats every nine rows. Compute each independent
    // source-FMA oracle once, then inspect every GPU output (including all
    // M2048 rows) without repeating the same host dot product thousands of times.
    for (uint32_t row = 0; row < reference_rows; ++row)
        for (uint32_t col = 0; col < outputs; ++col) {
            float expected = 0.f;
            for (uint32_t i = 0; i < k; ++i) {
                const size_t wi = (size_t)col * k + i;
                const float w = type == LIE_GGUF_F32 ? ((float *)hw)[wi] : from_f16(((uint16_t *)hw)[wi]);
                expected = fmaf(from_bf16(hx[(size_t)row * stride + i]), w, expected);
            }
            reference[(size_t)row * outputs + col] = expected;
        }
    for (uint32_t row = 0; row < rows; ++row)
        for (uint32_t col = 0; col < outputs; ++col) {
            float expected = reference[(size_t)(row % reference_rows) * outputs + col];
            const size_t at = (size_t)row * outputs + col;
            const float actual = output_f32 ? ((float *)hy)[at] : from_bf16(((uint16_t *)hy)[at]);
            if (!output_f32) expected = from_bf16(bf16(expected));
            const float tolerance = special == 1u ? 0.f :
                .0001f + fabsf(expected) * (output_f32 ? .00002f : .008f);
            if (!isfinite(actual) || fabsf(actual - expected) > tolerance) {
                fprintf(stderr, "native mismatch M=%u row=%u col=%u type=%u: %.9g != %.9g\n",
                    rows, row, col, type, actual, expected);
                goto done;
            }
        }
    if (rows == 1u && outputs == 1u && k == 2560u) {
        const float candidate = output_f32 ? ((float *)hy)[0] : from_bf16(((uint16_t *)hy)[0]);
        if (lie_test_native_mm_legacy_narrow_enqueue(&a,&e) != LIE_OK ||
            !cuda_ok(cudaStreamSynchronize(stream),"legacy narrow completion") ||
            !cuda_ok(cudaMemcpy(hy,dy,y_bytes,cudaMemcpyDeviceToHost),"legacy narrow download"))
            goto done;
        const float legacy = output_f32 ? ((float *)hy)[0] : from_bf16(((uint16_t *)hy)[0]);
        const float tolerance = .0001f + fabsf(legacy) * (output_f32 ? .00002f : .008f);
        if (!isfinite(legacy) || fabsf(candidate-legacy) > tolerance) {
            fprintf(stderr,"narrow candidate differs from legacy type=%u: %.9g vs %.9g\n",
                type,candidate,legacy);
            goto done;
        }
        if (type == LIE_GGUF_F32 && output_f32 && !special) {
            cudaEvent_t start = NULL,stop = NULL;
            float elapsed[4] = {0.f};
            if (!cuda_ok(cudaEventCreate(&start),"narrow timer start") ||
                !cuda_ok(cudaEventCreate(&stop),"narrow timer stop")) {
                if (start) cudaEventDestroy(start);
                if (stop) cudaEventDestroy(stop);
                goto done;
            }
            int timing_ok = 1;
            for(unsigned pass=0;pass<4u && timing_ok;++pass) {
                const unsigned narrow=pass&1u;
                for(unsigned i=0;i<16u;++i) {
                    const lie_status s=narrow?lie_cuda_qwen4exp_scalar_mm_enqueue(&a,&e):
                        lie_test_native_mm_legacy_narrow_enqueue(&a,&e);
                    if(s!=LIE_OK){timing_ok=0;break;}
                }
                if(timing_ok)timing_ok=cuda_ok(cudaStreamSynchronize(stream),"narrow warmup");
                if(timing_ok)timing_ok=cuda_ok(cudaEventRecord(start,stream),"narrow timer begin");
                for(unsigned i=0;i<512u && timing_ok;++i) {
                    const lie_status s=narrow?lie_cuda_qwen4exp_scalar_mm_enqueue(&a,&e):
                        lie_test_native_mm_legacy_narrow_enqueue(&a,&e);
                    if(s!=LIE_OK)timing_ok=0;
                }
                if(timing_ok)timing_ok=cuda_ok(cudaEventRecord(stop,stream),"narrow timer end")&&
                    cuda_ok(cudaEventSynchronize(stop),"narrow timer completion")&&
                    cuda_ok(cudaEventElapsedTime(&elapsed[pass],start,stop),"narrow timer elapsed");
            }
            cudaEventDestroy(start);cudaEventDestroy(stop);
            if(!timing_ok)goto done;
            printf("{\"narrow_f32_k2560_ms_per_512\":{\"legacy\":[%.6f,%.6f],\"candidate\":[%.6f,%.6f]}}\n",
                elapsed[0],elapsed[2],elapsed[1],elapsed[3]);
        }
    }
    if (outputs==4u && k==10240u && type==LIE_GGUF_F16 && output_f32) {
        candidate_output=malloc(y_bytes);
        if(!candidate_output)goto done;
        memcpy(candidate_output,hy,y_bytes);
        if(lie_cuda_qwen4exp_scalar_mm_enqueue(&a,&e)!=LIE_OK ||
           !cuda_ok(cudaStreamSynchronize(stream),"legacy N4 completion") ||
           !cuda_ok(cudaMemcpy(hy,dy,y_bytes,cudaMemcpyDeviceToHost),"legacy N4 download"))
            goto done;
        for(size_t i=0;i<(size_t)rows*outputs;++i) {
            const float candidate=((float *)candidate_output)[i],legacy=((float *)hy)[i];
            const float tolerance=.0001f+fabsf(legacy)*.00002f;
            if(!isfinite(legacy)||fabsf(candidate-legacy)>tolerance) {
                fprintf(stderr,"padded N4 differs from native scalar row=%zu: %.9g vs %.9g\n",
                    i/outputs,(double)candidate,(double)legacy);
                goto done;
            }
        }
        cudaEvent_t start=NULL,stop=NULL;
        float elapsed[4]={0.f};
        if(!cuda_ok(cudaEventCreate(&start),"N4 timer start")||
           !cuda_ok(cudaEventCreate(&stop),"N4 timer stop")) {
            if(start)cudaEventDestroy(start);
            if(stop)cudaEventDestroy(stop);
            goto done;
        }
        const unsigned iterations=rows==1u?512u:64u;
        int timing_ok=1;
        for(unsigned pass=0;pass<4u && timing_ok;++pass) {
            const unsigned padded=pass&1u;
            for(unsigned i=0;i<8u;++i) {
                const lie_status s=padded?lie_test_native_mm_padded_n4_enqueue(&a,&e):
                    lie_cuda_qwen4exp_scalar_mm_enqueue(&a,&e);
                if(s!=LIE_OK){timing_ok=0;break;}
            }
            if(timing_ok)timing_ok=cuda_ok(cudaStreamSynchronize(stream),"N4 warmup");
            if(timing_ok)timing_ok=cuda_ok(cudaEventRecord(start,stream),"N4 timer begin");
            for(unsigned i=0;i<iterations && timing_ok;++i) {
                const lie_status s=padded?lie_test_native_mm_padded_n4_enqueue(&a,&e):
                    lie_cuda_qwen4exp_scalar_mm_enqueue(&a,&e);
                if(s!=LIE_OK)timing_ok=0;
            }
            if(timing_ok)timing_ok=cuda_ok(cudaEventRecord(stop,stream),"N4 timer end")&&
                cuda_ok(cudaEventSynchronize(stop),"N4 timer completion")&&
                cuda_ok(cudaEventElapsedTime(&elapsed[pass],start,stop),"N4 timer elapsed");
        }
        cudaEventDestroy(start);cudaEventDestroy(stop);
        if(!timing_ok)goto done;
        printf("{\"native_f16_n4_k10240\":{\"rows\":%u,\"calls\":%u,\"scalar_ms\":[%.6f,%.6f],\"padded_tensorcore_ms\":[%.6f,%.6f]}}\n",
            rows,iterations,elapsed[0],elapsed[2],elapsed[1],elapsed[3]);
        if(rows==1u) {
            if(lie_test_native_mm_n4_split8_enqueue(&a,&e)!=LIE_OK ||
               !cuda_ok(cudaStreamSynchronize(stream),"N4 split8 completion") ||
               !cuda_ok(cudaMemcpy(candidate_output,dy,y_bytes,cudaMemcpyDeviceToHost),
                        "N4 split8 download"))goto done;
            for(unsigned i=0;i<4u;++i) {
                const float actual=((float *)candidate_output)[i];
                const float expected=reference[i];
                if(!isfinite(actual)||fabsf(actual-expected)>
                   .0001f+fabsf(expected)*.00002f) {
                    fprintf(stderr,"N4 split8 oracle mismatch col=%u: %.9g != %.9g\n",
                        i,(double)actual,(double)expected);
                    goto done;
                }
            }
            float expanded[10240],source_output[4];
            for(unsigned i=0;i<10240u;++i)expanded[i]=from_bf16(hx[i]);
            if(!cuda_ok(cudaMalloc(&ds4_x,sizeof(expanded)),"DS4 source input allocation")||
               !cuda_ok(cudaMemcpy(ds4_x,expanded,sizeof(expanded),cudaMemcpyHostToDevice),
                        "DS4 source input upload")||
               lie_test_ds4_n4_f32_input_enqueue(&a,ds4_x,&e)!=LIE_OK||
               !cuda_ok(cudaStreamSynchronize(stream),"DS4 source completion")||
               !cuda_ok(cudaMemcpy(source_output,dy,sizeof(source_output),cudaMemcpyDeviceToHost),
                        "DS4 source download"))goto done;
            if(memcmp(source_output,candidate_output,sizeof(source_output))) {
                fputs("DS4 N4 BF16 adapter differs from expanded F32 source\n",stderr);goto done;
            }
            puts("{\"ds4_n4_expanded_source_exact\":true}");
            cudaEvent_t a_start=NULL,a_stop=NULL;
            float paired[4]={0.f};
            int paired_ok=cuda_ok(cudaEventCreate(&a_start),"split8 timer start")&&
                          cuda_ok(cudaEventCreate(&a_stop),"split8 timer stop");
            for(unsigned pass=0;pass<4u&&paired_ok;++pass) {
                const unsigned split8=pass&1u;
                for(unsigned i=0;i<8u;++i) {
                    const lie_status s=split8?lie_test_native_mm_n4_split8_enqueue(&a,&e):
                        lie_cuda_qwen4exp_scalar_mm_enqueue(&a,&e);
                    if(s!=LIE_OK){paired_ok=0;break;}
                }
                if(paired_ok)paired_ok=cuda_ok(cudaStreamSynchronize(stream),"split8 warmup");
                if(paired_ok)paired_ok=cuda_ok(cudaEventRecord(a_start,stream),"split8 begin");
                for(unsigned i=0;i<512u&&paired_ok;++i) {
                    const lie_status s=split8?lie_test_native_mm_n4_split8_enqueue(&a,&e):
                        lie_cuda_qwen4exp_scalar_mm_enqueue(&a,&e);
                    if(s!=LIE_OK)paired_ok=0;
                }
                if(paired_ok)paired_ok=cuda_ok(cudaEventRecord(a_stop,stream),"split8 end")&&
                    cuda_ok(cudaEventSynchronize(a_stop),"split8 timer completion")&&
                    cuda_ok(cudaEventElapsedTime(&paired[pass],a_start,a_stop),"split8 elapsed");
            }
            if(a_start)cudaEventDestroy(a_start);
            if(a_stop)cudaEventDestroy(a_stop);
            if(!paired_ok)goto done;
            printf("{\"native_f16_n4_split8\":{\"calls\":512,\"scalar_ms\":[%.6f,%.6f],\"split8_ms\":[%.6f,%.6f],\"source_fma_oracle\":true}}\n",
                paired[0],paired[2],paired[1],paired[3]);
        }
        if(rows<=8u) {
            if(!cuda_ok(cudaMemsetAsync(dy,0xff,y_bytes,stream),"N4 row CTA output poison") ||
               lie_test_native_mm_n4_rowcta_enqueue(&a,&e)!=LIE_OK ||
               !cuda_ok(cudaStreamSynchronize(stream),"N4 row CTA completion") ||
               !cuda_ok(cudaMemcpy(candidate_output,dy,y_bytes,cudaMemcpyDeviceToHost),
                        "N4 row CTA download") ||
               memcmp(candidate_output,hy,y_bytes)!=0) {
                fprintf(stderr,"N4 row CTA differs from original scalar bytes\n");
                goto done;
            }
            cudaEvent_t r_start=NULL,r_stop=NULL;
            float row_time[4]={0.f};
            int row_ok=cuda_ok(cudaEventCreate(&r_start),"row CTA timer start")&&
                       cuda_ok(cudaEventCreate(&r_stop),"row CTA timer stop");
            for(unsigned pass=0;pass<4u&&row_ok;++pass) {
                const unsigned rowcta=pass==1u||pass==2u;
                for(unsigned i=0;i<8u;++i) {
                    const lie_status s=rowcta?lie_test_native_mm_n4_rowcta_enqueue(&a,&e):
                        lie_cuda_qwen4exp_scalar_mm_enqueue(&a,&e);
                    if(s!=LIE_OK){row_ok=0;break;}
                }
                if(row_ok)row_ok=cuda_ok(cudaStreamSynchronize(stream),"row CTA warmup");
                if(row_ok)row_ok=cuda_ok(cudaEventRecord(r_start,stream),"row CTA begin");
                for(unsigned i=0;i<512u&&row_ok;++i) {
                    const lie_status s=rowcta?lie_test_native_mm_n4_rowcta_enqueue(&a,&e):
                        lie_cuda_qwen4exp_scalar_mm_enqueue(&a,&e);
                    if(s!=LIE_OK)row_ok=0;
                }
                if(row_ok)row_ok=cuda_ok(cudaEventRecord(r_stop,stream),"row CTA end")&&
                    cuda_ok(cudaEventSynchronize(r_stop),"row CTA timer completion")&&
                    cuda_ok(cudaEventElapsedTime(&row_time[pass],r_start,r_stop),
                            "row CTA elapsed");
            }
            if(r_start)cudaEventDestroy(r_start);
            if(r_stop)cudaEventDestroy(r_stop);
            if(!row_ok)goto done;
            printf("{\"native_f16_n4_rowcta\":{\"rows\":%u,\"stride\":%u,\"calls\":512,"
                   "\"scalar_ms\":[%.6f,%.6f],\"rowcta_ms\":[%.6f,%.6f],\"bitwise_equal\":true}}\n",
                rows,stride,row_time[0],row_time[3],row_time[1],row_time[2]);
        }
    }
    ok = 1;
done:
    if (ds4_x) cudaFree(ds4_x);
    if (dx) cudaFree(dx);
    if (dw) cudaFree(dw);
    if (dy) cudaFree(dy);
    if (dp) cudaFree(dp);
    free(hx); free(hw); free(hy); free(reference); free(candidate_output);
    return ok;
}

int main(int argc,char **argv) {
    const int cohort=argc==2&&!strcmp(argv[1],"--n4-cohort");
    if(argc!=1&&!cohort)return 2;
    int devices = 0;
    if (!cuda_ok(cudaGetDeviceCount(&devices), "device query") || !devices) return 77;
    cudaStream_t stream = NULL;
    if (!cuda_ok(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream")) return 1;
    int ok = 1;
    if(cohort) {
        for(unsigned rows=2u;rows<=8u&&ok;++rows)
            ok=run_case(rows,4u,10240u,10240u+(rows&1u),LIE_GGUF_F16,0u,1u,0u,stream);
    } else ok = run_case(1u, 67u, 256u, 256u, LIE_GGUF_F32, 1u, 1u, 0u, stream) &&
        run_case(17u, 67u, 256u, 257u, LIE_GGUF_F32, 0u, 1u, 0u, stream) &&
        run_case(129u, 67u, 256u, 256u, LIE_GGUF_F32, 1u, 1u, 0u, stream) &&
        run_case(129u, 67u, 256u, 256u, LIE_GGUF_F16, 0u, 0u, 0u, stream) &&
        run_case(2048u, 513u, 2560u, 2560u, LIE_GGUF_F32, 1u, 1u, 0u, stream) &&
        run_case(129u, 67u, 2560u, 2560u, LIE_GGUF_F32, 0u, 0u, 0u, stream) &&
        run_case(1u, 1u, 2560u, 2560u, LIE_GGUF_F32, 0u, 1u, 0u, stream) &&
        run_case(1u, 1u, 2560u, 2560u, LIE_GGUF_F16, 0u, 0u, 0u, stream) &&
        run_case(1u, 1u, 2560u, 2560u, LIE_GGUF_F32, 0u, 1u, 1u, stream) &&
        run_case(1u, 1u, 2560u, 2560u, LIE_GGUF_F32, 0u, 1u, 2u, stream) &&
        run_case(1u, 4u, 10240u, 10240u, LIE_GGUF_F16, 0u, 1u, 0u, stream) &&
        run_case(2048u, 4u, 10240u, 10240u, LIE_GGUF_F16, 0u, 1u, 0u, stream) &&
        run_case(17u, 31u, 70u, 71u, LIE_GGUF_F16, 0u, 1u, 0u, stream) &&
        run_case(1u, 67u, 256u, 256u, LIE_GGUF_F32, 1u, 1u, 1u, stream) &&
        run_case(1u, 67u, 256u, 256u, LIE_GGUF_F32, 1u, 1u, 2u, stream);
    const int sync_ok = cuda_ok(cudaStreamSynchronize(stream), "final completion");
    const int close_ok = cuda_ok(cudaStreamDestroy(stream), "stream close");
    if(ok && sync_ok && close_ok)
        puts(cohort ?
            "{\"scope\":\"synthetic-native-f16-n4-cohort\",\"cases\":7,\"bitwise_equal\":true}" :
            "{\"scope\":\"synthetic-native-f16-f32\",\"cases\":15,\"source_fma_oracles\":true,\"wide_f32_m2048\":true,\"narrow_n1_k2560\":true,\"narrow_n4_k10240\":true}");
    return ok && sync_ok && close_ok ? 0 : 1;
}
