/* SPDX-License-Identifier: MIT */
/* Operator-only diagnostic with the same read-only host mapping used by the
 * model. The complete F32 output must match the original per-token kernel. */
static void bf16_mapped_group_case(unsigned k,unsigned m) {
    enum {TOKENS=2048,WARMUPS=3,REPETITIONS=9};
    const size_t wb=(size_t)k*m*2,xb=(size_t)TOKENS*k*4,yb=(size_t)TOKENS*m*4;
    uint16_t *w=mmap(NULL,wb,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    float *x=malloc(xb),*control=malloc(yb),*actual=malloc(yb);
    CHECK(w!=MAP_FAILED && x && control && actual);
    for(size_t i=0;i<wb/2;++i) {
        float f=value((unsigned)i)/128;uint32_t bits;memcpy(&bits,&f,4);
        w[i]=(uint16_t)(bits>>16);
    }
    for(size_t i=0;i<xb/4;++i)x[i]=value((unsigned)i*17+5)/11;
    CHECK(mprotect(w,wb,PROT_READ)==0);
    CHECK(lie_glm53_gpu_open(&gpu,&error)==LIE_OK);
    lie_glm53_gpu_buffer *dw=NULL;
    CHECK(lie_glm53_gpu_register(gpu,w,wb,&dw,&error)==LIE_OK);
    lie_glm53_gpu_buffer *dx=alloc(xb,x),*reference=alloc(yb,NULL),*grouped=alloc(yb,NULL);
    CHECK(lie_glm53_gpu_matrix_batch(gpu,reference,dw,30,k,m,1,dx,TOKENS,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_bf16_batch(gpu,grouped,dw,k,m,dx,TOKENS,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_read(gpu,reference,control,yb,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_read(gpu,grouped,actual,yb,&error)==LIE_OK);
    CHECK(memcmp(control,actual,yb)==0);
    for(unsigned i=0;i<WARMUPS;++i)
        CHECK(lie_glm53_gpu_bf16_batch(gpu,grouped,dw,k,m,dx,TOKENS,&error)==LIE_OK);
    double seconds[REPETITIONS];
    for(unsigned i=0;i<REPETITIONS;++i) {
        double start=hc_decode_clock();
        CHECK(lie_glm53_gpu_bf16_batch(gpu,grouped,dw,k,m,dx,TOKENS,&error)==LIE_OK);
        seconds[i]=hc_decode_clock()-start;
        CHECK(isfinite(seconds[i]) && seconds[i]>0);
    }
    printf("{\"event\":\"bf16_mapped_group\",\"columns\":%u,\"rows\":%u,"
        "\"tokens\":%u,\"mapped_weight_bytes\":%zu,\"warmups\":%u,"
        "\"original_gpu_bytes_equal\":true,\"seconds\":[",
        k,m,TOKENS,wb,WARMUPS);
    for(unsigned i=0;i<REPETITIONS;++i)printf("%s%.9f",i?",":"",seconds[i]);
    printf("],\"original_model\":false,\"model_throughput\":false}\n");fflush(stdout);
    CHECK(lie_glm53_gpu_close(&gpu,&error)==LIE_OK);
    CHECK(munmap(w,wb)==0);
    free(x);free(control);free(actual);
}
static int bf16_mapped_group_rate(void) {
    bf16_mapped_group_case(16384,24);
    bf16_mapped_group_case(4096,128);
    bf16_mapped_group_case(1536,4096);
    bf16_mapped_group_case(4096,32);
    printf("{\"event\":\"complete\",\"checks\":%zu,\"pass\":true}\n",checks);
    return 0;
}
