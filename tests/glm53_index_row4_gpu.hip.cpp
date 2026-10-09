/* SPDX-License-Identifier: MIT */
/* Synthetic same-input exact-score and device-time screen. GPU-only fixture;
 * never original-model quality or a canonical synapse-lie-bench result. */
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "../src/models/glm53/index_scores_prefill.hip.inc"

static void check(hipError_t rc,const char *operation) {
    if(rc==hipSuccess)return;
    std::fprintf(stderr,"%s: %s\n",operation,hipGetErrorString(rc));
    std::exit(2);
}
template<class T> static T *upload(const std::vector<T> &host) {
    T *out=nullptr;
    check(hipMalloc(&out,host.size()*sizeof(T)),"allocate");
    check(hipMemcpy(out,host.data(),host.size()*sizeof(T),hipMemcpyHostToDevice),"upload");
    return out;
}
static void run(unsigned position,unsigned tokens) {
    const unsigned pools=(position+tokens)/4,stride=pools;
    const size_t cells=(size_t)tokens*stride,extra=64;
    std::vector<__half> keys((size_t)pools*128);
    std::vector<float> query((size_t)tokens*4096),weights((size_t)tokens*32);
    std::vector<float> reference(cells+extra),candidate(cells+extra);
    for(size_t i=0;i<keys.size();++i)
        keys[i]=__float2half_rn(float(int((i*43+i/128)%509)-254)*0.002f);
    for(size_t i=0;i<query.size();++i)
        query[i]=float(int((i*37+i/128)%1021)-510)*0.0013f;
    for(size_t i=0;i<weights.size();++i)
        weights[i]=float(int((i*17+i/32)%211)-105)*0.004f;
    const uint32_t sentinel_bits=0x7fc00000U;
    for(size_t i=0;i<reference.size();++i)
        std::memcpy(&reference[i],&sentinel_bits,sizeof(sentinel_bits));
    candidate=reference;
    __half *dk=upload(keys);
    float *dq=upload(query),*dw=upload(weights);
    float *da=upload(reference),*db=upload(candidate);
    auto one_row=[&]() {
        hipLaunchKernelGGL(index_scores_prefill,dim3(pools,tokens),dim3(256),0,0,
            da,dk,dq,dw,position,stride);
        check(hipGetLastError(),"one-row launch");
    };
    auto four_rows=[&]() {
        hipLaunchKernelGGL(index_scores_prefill_row4,dim3((pools+3)/4,tokens),dim3(256),0,0,
            db,dk,dq,dw,position,stride);
        check(hipGetLastError(),"four-row launch");
    };
    one_row();four_rows();check(hipDeviceSynchronize(),"warmup");
    hipEvent_t start,stop;
    check(hipEventCreate(&start),"start event");
    check(hipEventCreate(&stop),"stop event");
    float one_ms[5],four_ms[5];
    auto time=[&](auto launch,float &milliseconds) {
        check(hipEventRecord(start),"event start");
        launch();
        check(hipEventRecord(stop),"event stop");
        check(hipEventSynchronize(stop),"event wait");
        check(hipEventElapsedTime(&milliseconds,start,stop),"event elapsed");
    };
    for(unsigned rep=0;rep<5;++rep) {
        if(rep&1) {time(four_rows,four_ms[rep]);time(one_row,one_ms[rep]);}
        else {time(one_row,one_ms[rep]);time(four_rows,four_ms[rep]);}
    }
    check(hipMemcpy(reference.data(),da,reference.size()*sizeof(float),hipMemcpyDeviceToHost),
        "one-row download");
    check(hipMemcpy(candidate.data(),db,candidate.size()*sizeof(float),hipMemcpyDeviceToHost),
        "four-row download");
    size_t live=0;
    for(unsigned t=0;t<tokens;++t) {
        const unsigned n=position+t+1<=2048?0:(position+t+1)/4;
        for(unsigned row=0;row<stride;++row) {
            const size_t at=(size_t)t*stride+row;
            if(std::memcmp(&reference[at],&candidate[at],sizeof(float))!=0) {
                std::fprintf(stderr,"score mismatch at token %u pool %u\n",t,row);
                std::exit(3);
            }
            if(row<n) {
                if(std::memcmp(&reference[at],&sentinel_bits,sizeof(float))==0) {
                    std::fprintf(stderr,"live score unwritten at token %u pool %u\n",t,row);
                    std::exit(3);
                }
                ++live;
            } else if(std::memcmp(&reference[at],&sentinel_bits,sizeof(float))!=0) {
                std::fprintf(stderr,"inactive score overwritten at token %u pool %u\n",t,row);
                std::exit(3);
            }
        }
    }
    for(size_t i=cells;i<cells+extra;++i)
        if(std::memcmp(&reference[i],&sentinel_bits,sizeof(float))!=0 ||
           std::memcmp(&candidate[i],&sentinel_bits,sizeof(float))!=0) {
            std::fprintf(stderr,"score guard overwritten at offset %zu\n",i);
            std::exit(3);
        }
    std::sort(one_ms,one_ms+5);std::sort(four_ms,four_ms+5);
    std::printf("{\"position\":%u,\"tokens\":%u,\"live_scores\":%zu,"
        "\"score_bytes_equal\":true,\"one_row_ms_median\":%.9g,"
        "\"row4_ms_median\":%.9g,\"original_weights\":false,"
        "\"model_forward\":false}\n",
        position,tokens,live,one_ms[2],four_ms[2]);
    check(hipEventDestroy(start),"destroy start");
    check(hipEventDestroy(stop),"destroy stop");
    check(hipFree(dk),"free keys");check(hipFree(dq),"free query");
    check(hipFree(dw),"free weights");check(hipFree(da),"free control");
    check(hipFree(db),"free candidate");
}
int main(int argc,char **argv) {
    if(argc==1) {run(2044,9);run(14336,2048);return 0;}
    if(argc==2 && std::strcmp(argv[1],"--128k-component")==0) {
        run(129024,2048);return 0;
    }
    std::fprintf(stderr,"Usage: test_glm53_index_row4_gpu [--128k-component]\n");
    return 2;
}
