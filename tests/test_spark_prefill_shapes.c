/* SPDX-License-Identifier: MIT */
/* GPU differential fixture against the preceding original-format N64 path. */
#include "cuda_spark_prefill_test.h"
#include "cuda_spark_prefill_policy.h"
#include "lie/gguf.h"
#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int cuda_ok(cudaError_t code) {
    if(code==cudaSuccess)return 1;
    fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(code));return 0;
}
static uint32_t mix(uint32_t x) {
    x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);
}
static uint16_t bf16(float value) {
    uint32_t bits;memcpy(&bits,&value,4u);bits+=0x7fffu+((bits>>16u)&1u);
    return (uint16_t)(bits>>16u);
}

static int run(unsigned format,unsigned tile,unsigned f32,unsigned mode,cudaStream_t stream,
    unsigned m,unsigned n,unsigned k) {
    const unsigned stride=k+(mode==1u);
    const size_t xb=((size_t)(m-1u)*stride+k)*2u;
    const size_t row_bytes=format?(size_t)k*(format==2u?4u:2u):(k/32u)*34u;
    const size_t wb=n*row_bytes,yb=(size_t)m*n*(f32?4u:2u);
    const unsigned offset=mode==1u?(format==2u?4u:2u):0u;
    unsigned char *x=NULL,*w=NULL,*a=NULL,*b=NULL;
    void *dx_base=NULL,*dw_base=NULL,*dx=NULL,*dw=NULL,*da=NULL,*db=NULL,*dp=NULL;
    unsigned *guard=NULL,guard_value=mode==3u;
    uint64_t pb=0;unsigned split=0;int ok=0;lie_error error={0};
    x=malloc(xb);w=malloc(wb);a=malloc(yb);b=malloc(yb);
    if(!x||!w||!a||!b)goto done;
    memset(x,0x39,xb);
    for(unsigned r=0;r<m;++r)for(unsigned c=0;c<k;++c)
        ((uint16_t*)x)[(size_t)r*stride+c]=bf16((float)((int)(mix(r*k+c+17u)%2047u)-1023)/127.f);
    if(!format)for(unsigned r=0;r<n;++r)for(unsigned g=0;g<k/32u;++g) {
        unsigned char *block=w+(size_t)r*row_bytes+g*34u;
        const uint16_t scale=(uint16_t)(0x3155u+mix(r+g)%511u);
        memcpy(block,&scale,2u);
        for(unsigned c=0;c<32u;++c)block[2u+c]=(unsigned char)(mix(r*k+g*32u+c+29u)%255u-127u);
    }
    else for(unsigned r=0;r<n;++r)for(unsigned c=0;c<k;++c) {
        const size_t index=(size_t)r*k+c;
        if(format==1u)((uint16_t*)w)[index]=(uint16_t)((0x32adu+mix((unsigned)index)%1023u)|
            ((r+c)%2u?0x8000u:0u));
        else ((float*)w)[index]=(float)((int)(mix((unsigned)index+71u)%131071u)-65535)/9973.f;
    }
    if(mode==2u) {
        /* One exceptional value must retain the old N64 fallback boundary;
         * neighboring N64 regions continue their exact component MMA chain. */
        const uint32_t subnormal=0x00000200u;
        memcpy((float*)w+5u*k+3u,&subnormal,4u);
    }
    if(!cuda_ok(cudaMalloc(&dx_base,xb+offset))||!cuda_ok(cudaMalloc(&dw_base,wb+offset))||
       !cuda_ok(cudaMalloc(&da,yb+32u))||!cuda_ok(cudaMalloc(&db,yb+32u))||
       !cuda_ok(cudaMalloc((void**)&guard,4u)))goto done;
    dx=(unsigned char*)dx_base+offset;dw=(unsigned char*)dw_base+offset;
    if(!cuda_ok(cudaMemcpy(dx,x,xb,cudaMemcpyHostToDevice))||
       !cuda_ok(cudaMemcpy(dw,w,wb,cudaMemcpyHostToDevice))||
       !cuda_ok(cudaMemcpy(guard,&guard_value,4u,cudaMemcpyHostToDevice))||
       !cuda_ok(cudaMemset(da,0xa5,yb+32u))||!cuda_ok(cudaMemset(db,0xa5,yb+32u)))goto done;
    if(!format) {
        if(lie_cuda_q8_0_mm_partial_bytes(m,n,k,&pb,&split,&error)!=LIE_OK)goto failed;
    } else if(lie_cuda_qwen4exp_scalar_mm_partial_bytes(m,n,k,&pb,&split,&error)!=LIE_OK)goto failed;
    if(pb&&!cuda_ok(cudaMalloc(&dp,(size_t)pb)))goto done;
    if(!format) {
        lie_cuda_q8_0_mm_args args={.abi_version=LIE_CUDA_Q8_0_MM_ABI,.struct_bytes=sizeof(args),
            .m=m,.n=n,.k=k,.input_stride=stride,.output_f32=f32,.mode=LIE_CUDA_QMM_PREFILL,.stream=stream,
            .x={dx,xb},.weights={dw,wb},.output={da,yb},.partials={dp,pb}};
        const lie_cuda_span gs={guard,4u};
        if(m==2048u) {
            if(lie_test_q8_0_mm_prefill_tile_enqueue(&args,gs,0,&error)!=LIE_OK)goto failed;
            args.output.data=db;
            if(lie_cuda_q8_0_mm_guarded_enqueue(&args,gs,&error)!=LIE_OK)goto failed;
        } else {
            if(lie_test_q8_0_mm_legacy_prefill_enqueue(&args,gs,&error)!=LIE_OK)goto failed;
            args.output.data=db;
            if(lie_test_q8_0_mm_prefill_tile_enqueue(&args,gs,tile,&error)!=LIE_OK)goto failed;
        }
        if(m!=2048u&&!tile&&!mode) {
            /* The ordinary dispatcher must select the same default tile. */
            if(!cuda_ok(cudaStreamSynchronize(stream))||
               !cuda_ok(cudaMemcpy(b,db,yb,cudaMemcpyDeviceToHost)))goto done;
            if(lie_cuda_q8_0_mm_guarded_enqueue(&args,gs,&error)!=LIE_OK)goto failed;
            if(!cuda_ok(cudaStreamSynchronize(stream))||
               !cuda_ok(cudaMemcpy(a,db,yb,cudaMemcpyDeviceToHost))||memcmp(a,b,yb))goto failed;
        }
    } else {
        lie_cuda_qwen4exp_scalar_mm_args args={.abi_version=LIE_CUDA_QWEN4EXP_SCALAR_MM_ABI,
            .struct_bytes=sizeof(args),.m=m,.n=n,.k=k,.input_stride=stride,
            .weight_type=format==2u?LIE_GGUF_F32:LIE_GGUF_F16,.output_f32=f32,.stream=stream,
            .x={dx,xb},.weights={dw,wb},.output={da,yb},.partials={dp,pb}};
        if(lie_test_native_mm_legacy_prefill_enqueue(&args,&error)!=LIE_OK)goto failed;
        args.output.data=db;
        if(lie_test_native_mm_prefill_tile_enqueue(&args,tile,&error)!=LIE_OK)goto failed;
        if(!tile&&!mode) {
            if(!cuda_ok(cudaStreamSynchronize(stream))||
               !cuda_ok(cudaMemcpy(b,db,yb,cudaMemcpyDeviceToHost)))goto done;
            if(lie_cuda_qwen4exp_scalar_mm_enqueue(&args,&error)!=LIE_OK)goto failed;
            if(!cuda_ok(cudaStreamSynchronize(stream))||
               !cuda_ok(cudaMemcpy(a,db,yb,cudaMemcpyDeviceToHost))||memcmp(a,b,yb))goto failed;
        }
    }
    if(!cuda_ok(cudaStreamSynchronize(stream))||!cuda_ok(cudaMemcpy(a,da,yb,cudaMemcpyDeviceToHost))||
       !cuda_ok(cudaMemcpy(b,db,yb,cudaMemcpyDeviceToHost)))goto done;
    if(memcmp(a,b,yb)) {
        size_t first=0;while(first<yb&&a[first]==b[first])++first;
        fprintf(stderr,"Prefill mismatch format=%u tile=%u f32=%u mode=%u byte=%zu\n",
            format,tile,f32,mode,first);goto done;
    }
    if(mode==3u)
        for(size_t i=0;i<yb;++i)
            if(b[i]!=0xa5u)goto failed;
    {
        unsigned char tail[32];
        if(!cuda_ok(cudaMemcpy(tail,(unsigned char*)db+yb,32u,cudaMemcpyDeviceToHost)))goto done;
        for(unsigned i=0;i<32u;++i)if(tail[i]!=0xa5u)goto failed;
    }
    ok=1;goto done;
failed:
    fprintf(stderr,"Prefill case failed format=%u tile=%u f32=%u mode=%u: %s\n",
        format,tile,f32,mode,error.message);
done:
    if(dx_base)cudaFree(dx_base);
    if(dw_base)cudaFree(dw_base);
    if(da)cudaFree(da);
    if(db)cudaFree(db);
    if(dp)cudaFree(dp);
    if(guard)cudaFree(guard);
    free(x);free(w);free(a);free(b);return ok;
}

int main(int argc,char **argv) {
    int devices=0;
    if(cudaGetDeviceCount(&devices)!=cudaSuccess||!devices)return 77;
    if(argc>2)return 2;
    const int fixed=argc==2&&!strcmp(argv[1],"--fixed2048-q8");
    const int quick=argc==2&&!strcmp(argv[1],"--racecheck");
    if(argc==2&&!fixed&&!quick)return 2;
    cudaStream_t stream=NULL;
    if(!cuda_ok(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)))return 1;
    if(fixed) {
        const unsigned shapes[][3]={{640,2560,1},{2560,640,0},{2560,6144,0},
                                    {13952,2560,0},{16384,2560,0}};
        int ok=1;
        for(unsigned i=0;i<sizeof(shapes)/sizeof(*shapes)&&ok;++i)
            for(unsigned blocked=0;blocked<2&&ok;++blocked)
                ok=run(0,0,shapes[i][2],blocked?3u:0u,stream,2048u,shapes[i][0],shapes[i][1]);
        if(!cuda_ok(cudaStreamDestroy(stream))||!ok)return 1;
        puts("{\"scope\":\"synthetic-original-q8-fixed2048\",\"shapes\":5,"
             "\"default_output_bitwise\":true,\"guard_and_tail\":true}");
        return 0;
    }
    unsigned cases=0;
    for(unsigned tile=0;tile<LIE_SPARK_PREFILL_SHAPES;++tile) {
        if(quick&&tile!=0u&&tile!=7u)continue;
        for(unsigned format=0;format<3u;++format)for(unsigned f32=0;f32<2u;++f32)
            for(unsigned mode=0;mode<4u;++mode) {
                if(mode==2u&&format!=2u)continue;
                if(mode==3u&&format!=0u)continue;
                if(!run(format,tile,f32,mode,stream,129u,333u,256u)) {cudaStreamDestroy(stream);return 1;}
                ++cases;
            }
    }
    if(!cuda_ok(cudaStreamDestroy(stream)))return 1;
    printf("{\"scope\":\"synthetic-spark-wide-prefill\",\"cases\":%u,\"shape_variants\":%u,"
        "\"legacy_n64_bitwise_exact\":true,\"default_dispatch_exact\":true,"
        "\"unaligned_source\":true,\"exceptional_n64_boundary\":true,\"guard_and_tail\":true}\n",
        cases,quick?2u:LIE_SPARK_PREFILL_SHAPES);
    return 0;
}
