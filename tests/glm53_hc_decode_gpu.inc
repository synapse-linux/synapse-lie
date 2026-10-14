/* SPDX-License-Identifier: MIT */
/* New-only operator fixture, not model inference or canonical throughput.
 * Rotate90 original BF16 matrices (67.5MiB) in read-only mapped memory,
 * matching the weight allocation kind and mHC count of one Flash decode. */
#include <time.h>
static void *hc_decode_host;
static size_t hc_decode_host_bytes,hc_decode_fp64;
static size_t hc_decode_bitwise_mismatches,hc_decode_fp64_tolerance_flags;
static size_t hc_decode_nonfinite_values;
static double hc_decode_max_abs_vs_matvec,hc_decode_max_abs_vs_fp64;
static double hc_decode_max_rel_vs_fp64;
static double hc_decode_reference_seconds,hc_decode_candidate_seconds;
static double hc_decode_clock(void) {
    struct timespec t;CHECK(clock_gettime(CLOCK_MONOTONIC,&t)==0);
    return t.tv_sec+t.tv_nsec*1e-9;
}
static void hc_decode_comparison(void) {
    enum {K=16384,M=24,BANKS=90};
    hc_decode_host_bytes=(size_t)BANKS*M*K*2;
    hc_decode_host=mmap(NULL,hc_decode_host_bytes,PROT_READ|PROT_WRITE,
        MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    CHECK(hc_decode_host!=MAP_FAILED);
    unsigned char *weights=hc_decode_host;
    float *x=malloc((size_t)BANKS*K*4);
    float *a=malloc((size_t)BANKS*M*4),*b=malloc((size_t)BANKS*M*4);
    CHECK(x && a && b);
    for(unsigned bank=0;bank<BANKS;++bank) {
        for(unsigned i=0;i<K;++i) {
            float f=value(i+bank*13)/17;
            if(bank==0)f=0;
            if(bank==1)f=(i&1)?-0.001f:0.001f;
            if(bank==2)f=(i==0 || i==K-1)?1:0;
            if(bank==3)f*=32;
            x[(size_t)bank*K+i]=f;
        }
        for(unsigned row=0;row<M;++row)for(unsigned i=0;i<K;++i) {
            float f=value(i+bank*41+row*19)/128;
            uint32_t bits;memcpy(&bits,&f,4);bits>>=16;
            size_t at=(((size_t)bank*M+row)*K+i)*2;
            weights[at]=(unsigned char)bits;weights[at+1]=(unsigned char)(bits>>8);
        }
    }
    CHECK(mprotect(hc_decode_host,hc_decode_host_bytes,PROT_READ)==0);
    lie_glm53_gpu_buffer *all_w=NULL;
    CHECK(lie_glm53_gpu_register(gpu,hc_decode_host,hc_decode_host_bytes,&all_w,&error)==LIE_OK);
    lie_glm53_gpu_buffer *all_x=alloc((size_t)BANKS*K*4,x);
    lie_glm53_gpu_buffer *oa=alloc((size_t)BANKS*M*4,NULL),*ob=alloc((size_t)BANKS*M*4,NULL);
    lie_glm53_gpu_buffer *w[BANKS],*input[BANKS],*ca[BANKS],*cb[BANKS];
    for(unsigned bank=0;bank<BANKS;++bank) {
        CHECK(lie_glm53_gpu_view(gpu,all_w,(size_t)bank*M*K*2,M*K*2,&w[bank],&error)==LIE_OK);
        CHECK(lie_glm53_gpu_view(gpu,all_x,(size_t)bank*K*4,K*4,&input[bank],&error)==LIE_OK);
        CHECK(lie_glm53_gpu_view(gpu,oa,(size_t)bank*M*4,M*4,&ca[bank],&error)==LIE_OK);
        CHECK(lie_glm53_gpu_view(gpu,ob,(size_t)bank*M*4,M*4,&cb[bank],&error)==LIE_OK);
    }
    /* Exercise both paths before the single complete90-projection timed pair. */
    for(unsigned bank=0;bank<BANKS;++bank) {
        CHECK(lie_glm53_gpu_matvec(gpu,ca[bank],w[bank],30,K,M,1,0,input[bank],0,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_hc_decode(gpu,cb[bank],w[bank],input[bank],&error)==LIE_OK);
    }
    CHECK(lie_glm53_gpu_read(gpu,oa,a,(size_t)BANKS*M*4,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_read(gpu,ob,b,(size_t)BANKS*M*4,&error)==LIE_OK);
    float *candidate_snapshot=malloc((size_t)BANKS*M*4);CHECK(candidate_snapshot);
    for(unsigned bank=0;bank<BANKS;++bank)for(unsigned row=0;row<M;++row) {
        const size_t at=(size_t)bank*M+row;
        if(memcmp(a+at,b+at,sizeof(float)))++hc_decode_bitwise_mismatches;
        if(!isfinite(b[at])) { ++hc_decode_nonfinite_values; continue; }
        const double delta_matvec=fabs((double)b[at]-(double)a[at]);
        if(delta_matvec>hc_decode_max_abs_vs_matvec)
            hc_decode_max_abs_vs_matvec=delta_matvec;
        double expected=0;
        for(unsigned i=0;i<K;++i)expected+=decode(weights+((size_t)bank*M+row)*K*2,30,i)*x[(size_t)bank*K+i];
        const double delta=fabs((double)b[at]-expected);
        if(delta>hc_decode_max_abs_vs_fp64)hc_decode_max_abs_vs_fp64=delta;
        const double relative=delta/fmax(fabs(expected),1e-30);
        if(relative>hc_decode_max_rel_vs_fp64)hc_decode_max_rel_vs_fp64=relative;
        if(delta>8e-5+5e-5*fabs(expected))++hc_decode_fp64_tolerance_flags;
        ++hc_decode_fp64;
    }
    double start=hc_decode_clock();
    CHECK(lie_glm53_gpu_scope_begin(gpu,&error)==LIE_OK);
    for(unsigned bank=0;bank<BANKS;++bank)
        CHECK(lie_glm53_gpu_matvec(gpu,ca[bank],w[bank],30,K,M,1,0,input[bank],0,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_scope_end(gpu,&error)==LIE_OK);
    hc_decode_reference_seconds=hc_decode_clock()-start;
    start=hc_decode_clock();CHECK(lie_glm53_gpu_scope_begin(gpu,&error)==LIE_OK);
    for(unsigned bank=0;bank<BANKS;++bank)
        CHECK(lie_glm53_gpu_hc_decode(gpu,cb[bank],w[bank],input[bank],&error)==LIE_OK);
    CHECK(lie_glm53_gpu_scope_end(gpu,&error)==LIE_OK);
    hc_decode_candidate_seconds=hc_decode_clock()-start;
    CHECK(lie_glm53_gpu_read(gpu,ob,b,(size_t)BANKS*M*4,&error)==LIE_OK);
    memcpy(candidate_snapshot,b,(size_t)BANKS*M*4);
    lie_glm53_gpu_buffer *short_out=NULL,*short_w=NULL,*short_x=NULL,*unaligned=NULL;
    CHECK(lie_glm53_gpu_view(gpu,ob,0,M*4-1,&short_out,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_view(gpu,all_w,0,M*K*2-1,&short_w,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_view(gpu,all_x,0,K*4-1,&short_x,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_view(gpu,all_w,1,M*K*2,&unaligned,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_hc_decode(gpu,short_out,w[0],input[0],&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_hc_decode(gpu,cb[0],short_w,input[0],&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_hc_decode(gpu,cb[0],w[0],short_x,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_hc_decode(gpu,cb[0],unaligned,input[0],&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_hc_decode(gpu,input[0],w[0],input[0],&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_hc_decode(gpu,w[0],w[0],input[0],&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_read(gpu,ob,b,(size_t)BANKS*M*4,&error)==LIE_OK);
    CHECK(!memcmp(candidate_snapshot,b,(size_t)BANKS*M*4));
    free(candidate_snapshot);
    float *unchanged=malloc((size_t)BANKS*K*4);CHECK(unchanged);
    CHECK(lie_glm53_gpu_read(gpu,all_x,unchanged,(size_t)BANKS*K*4,&error)==LIE_OK);
    CHECK(!memcmp(x,unchanged,(size_t)BANKS*K*4));
    free(unchanged);free(x);free(a);free(b);
}
