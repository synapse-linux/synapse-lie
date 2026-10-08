/* SPDX-License-Identifier: MIT */
/* Existing numerical fixture: original BF16/F32 dots, unchanged tolerances,
 * read-only mapped weights and complete output comparisons. Timings are
 * operator diagnostics, including numerical failures, never model throughput. */
static size_t bf_matrix_outside,bf_matrix_fp64_outside,bf_matrix_samples;
static void bf_matrix_case(unsigned k,unsigned m,unsigned n) {
    mmq_new_context();
    size_t wb=(size_t)m*k*2,xb=(size_t)n*k*4,yb=(size_t)n*m*4;
    uint16_t *w=mmap(NULL,wb,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    CHECK(w!=MAP_FAILED);
    float *x=malloc(xb);CHECK(x);
    for(size_t i=0;i<wb/2;++i) {
        float f=value((unsigned)i)/128;uint32_t bits;memcpy(&bits,&f,4);w[i]=(uint16_t)(bits>>16);
    }
    for(size_t i=0;i<xb/4;++i) {
        uint32_t z=(uint32_t)i+0x1234567u;z^=z<<13;z^=z>>17;z^=z<<5;
        uint32_t bits=((z&1)<<31)|((uint32_t)(120+(z%11))<<23)|(z&0x7fffffu);
        memcpy(x+i,&bits,4);
        if((i/k)%19==0)x[i]=0;
        if((i/k)%19==1)x[i]=(i&1)?-0.001001001f:0.001001001f;
    }
    CHECK(mprotect(w,wb,PROT_READ)==0);
    lie_glm53_gpu_buffer *dw=NULL;
    CHECK(lie_glm53_gpu_register(gpu,w,wb,&dw,&error)==LIE_OK);
    mmq_guard dx=mmq_buffer(xb,x),a=mmq_buffer(yb,NULL),b=mmq_buffer(yb,NULL);
    lie_glm53_gpu_buffer *short_out=NULL,*short_w=NULL,*unaligned=NULL;
    CHECK(lie_glm53_gpu_view(gpu,b.body,0,yb-1,&short_out,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_view(gpu,dw,0,wb-1,&short_w,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_view(gpu,dx.root,MMQ_GUARD+1,xb,&unaligned,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_bf16_matrix(gpu,short_out,dw,k,m,dx.body,n,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_bf16_matrix(gpu,b.body,short_w,k,m,dx.body,n,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_bf16_matrix(gpu,b.body,dw,k,m,unaligned,n,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_bf16_matrix(gpu,dx.body,dw,k,m,dx.body,n,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_bf16_matrix(gpu,b.body,dw,k,m,dx.body,0,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_bf16_matrix(gpu,b.body,dw,k,m,dx.body,2049,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_bf16_matrix(gpu,b.body,dw,k-1,m,dx.body,n,&error)==LIE_INVALID);
    mmq_sentinel(b);
    double start=hc_decode_clock();
    CHECK(lie_glm53_gpu_bf16_batch(gpu,a.body,dw,k,m,dx.body,n,&error)==LIE_OK);
    double reference_seconds=hc_decode_clock()-start;
    start=hc_decode_clock();
    CHECK(lie_glm53_gpu_bf16_matrix(gpu,b.body,dw,k,m,dx.body,n,&error)==LIE_OK);
    double candidate_seconds=hc_decode_clock()-start;
    float *control=(float *)mmq_read(a),*actual=(float *)mmq_read(b);
    size_t outside=0,changed=0,fp64_outside=0,samples=yb/4<10000?yb/4:1024;
    double max_delta=0,l2=0,ref_l2=0,fp64_peak=0;
    for(size_t i=0;i<yb/4;++i) {
        CHECK(isfinite(actual[i]) && isfinite(control[i]));
        double d=fabs((double)actual[i]-control[i]);
        if(d>max_delta)max_delta=d;
        l2+=d*d;ref_l2+=(double)control[i]*control[i];
        outside+=d>8e-5+5e-5*fabs(control[i]);
        changed+=memcmp(actual+i,control+i,4)!=0;
    }
    for(size_t j=0;j<samples;++j) {
        size_t index=samples==yb/4?j:j*(yb/4-1)/(samples-1),t=index/m,r=index%m;
        double expected=0;
        for(unsigned i=0;i<k;++i)
            expected+=decode((const unsigned char *)(w+r*k),30,i)*(double)x[t*k+i];
        double d=fabs((double)actual[index]-expected);
        fp64_outside+=d>8e-5+5e-5*fabs(expected);
        if(d>fp64_peak)fp64_peak=d;
    }
    mmq_unchanged(dx,x);mmq_guards(a);mmq_guards(b);
    printf("{\"event\":\"BF16_matrix\",\"columns\":%u,\"rows\":%u,\"tokens\":%u,"
        "\"outputs\":%zu,\"changed\":%zu,\"outside\":%zu,\"max_abs_delta\":%.17g,"
        "\"relative_l2\":%.17g,\"FP64_samples\":%zu,\"FP64_outside\":%zu,\"FP64_peak\":%.17g,"
        "\"reference_seconds\":%.9f,\"candidate_seconds\":%.9f,\"mapped_weight_bytes\":%zu,"
        "\"GPU_input_bytes\":%zu,\"original_model\":false,\"canonical_performance\":false}\n",
        k,m,n,yb/4,changed,outside,max_delta,ref_l2?sqrt(l2/ref_l2):0,samples,fp64_outside,
        fp64_peak,reference_seconds,candidate_seconds,wb,xb);fflush(stdout);
    bf_matrix_outside+=outside;bf_matrix_fp64_outside+=fp64_outside;bf_matrix_samples+=samples;
    free(control);free(actual);free(x);mmq_new_context();CHECK(munmap(w,wb)==0);
}
static int bf_matrix_comparisons(void) {
    CHECK(lie_glm53_gpu_open(&gpu,&error)==LIE_OK);
    bf_matrix_case(32,13,1);bf_matrix_case(128,67,17);
    bf_matrix_case(16384,24,2048);bf_matrix_case(4096,128,2048);
    bf_matrix_case(1536,4096,2048);bf_matrix_case(4096,32,2048);
    CHECK(lie_glm53_gpu_close(&gpu,&error)==LIE_OK);
    printf("{\"event\":\"BF16_matrix_summary\",\"checks\":%zu,\"outside\":%zu,"
        "\"FP64_samples\":%zu,\"FP64_outside\":%zu,\"pass\":%s}\n",checks,
        bf_matrix_outside,bf_matrix_samples,bf_matrix_fp64_outside,
        bf_matrix_outside || bf_matrix_fp64_outside?"false":"true");
    return bf_matrix_outside || bf_matrix_fp64_outside?1:0;
}
