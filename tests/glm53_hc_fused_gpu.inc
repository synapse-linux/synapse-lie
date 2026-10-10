/* SPDX-License-Identifier: MIT */
/* Synthetic operator A/B for the Kyojin two-pass mHC import. Numerical
 * differences are reported for inspection and never decide its performance
 * eligibility. This is not original-model inference. */
#if LIE_GLM53_HC_FUSED_PREFILL
static void hc_fused_case(unsigned tokens) {
    size_t xb=(size_t)tokens*16384*4, yb=(size_t)tokens*4096*4;
    float *x=malloc(xb),*control=malloc(yb),*candidate=malloc(yb);
    uint16_t *fn=malloc(24u*16384u*2u);
    float *scale=malloc(12),*base=malloc(96),*norm=malloc(4096*4u);
    CHECK(x&&control&&candidate&&fn&&scale&&base&&norm);
    for(size_t i=0;i<xb/4;++i)x[i]=value((unsigned)i*31+7)/73.0f;
    for(size_t i=0;i<24u*16384u;++i) {
        float v=value((unsigned)i*13+5)/257.0f;uint32_t bits;memcpy(&bits,&v,4);
        fn[i]=(uint16_t)(bits>>16);
    }
    for(unsigned i=0;i<3;++i)scale[i]=0.7f+0.2f*i;
    for(unsigned i=0;i<24;++i)base[i]=value(i*7+3)/91.0f;
    for(unsigned i=0;i<4096;++i)norm[i]=0.8f+0.0001f*(float)(i%100);
    lie_glm53_gpu_buffer *dx=alloc(xb,x),*dw=alloc(24u*16384u*2u,fn),
        *ds=alloc(12,scale),*db=alloc(96,base),*dn=alloc(4096*4u,norm),
        *flat=alloc((size_t)tokens*16384*4,NULL),
        *mix=alloc((size_t)tokens*24*4,NULL),*collapsed=alloc(yb,NULL),
        *y0=alloc(yb,NULL),*y1=alloc(yb,NULL),
        *split0=alloc((size_t)tokens*24*4,NULL),*split1=alloc((size_t)tokens*24*4,NULL),
        *scratch=alloc(1024u*1024u,NULL);
    double t0=hc_decode_clock();
    CHECK(lie_glm53_gpu_rms_batch(gpu,flat,dx,NULL,16384,tokens,&error)==LIE_OK);
#if LIE_GLM53_BF16_MATRIX
    if(tokens>=32)
        CHECK(lie_glm53_gpu_bf16_matrix(gpu,mix,dw,16384,24,flat,tokens,&error)==LIE_OK);
    else
#endif
        CHECK(lie_glm53_gpu_bf16_batch(gpu,mix,dw,16384,24,flat,tokens,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_hc_pre_batch(gpu,collapsed,split0,mix,dx,ds,db,tokens,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_rms_batch(gpu,y0,collapsed,dn,4096,tokens,&error)==LIE_OK);
    double reference=hc_decode_clock()-t0;
    t0=hc_decode_clock();
    CHECK(lie_glm53_gpu_hc_fused_prefill(gpu,y1,split1,scratch,dx,dw,ds,db,dn,tokens,&error)==LIE_OK);
    double fused=hc_decode_clock()-t0;
    CHECK(lie_glm53_gpu_read(gpu,y0,control,yb,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_read(gpu,y1,candidate,yb,&error)==LIE_OK);
    size_t changed=0,nonfinite=0;double peak_delta=0;
    for(size_t i=0;i<yb/4;++i) {
        double d=fabs((double)candidate[i]-control[i]);
        if(d>peak_delta)peak_delta=d;
        changed+=memcmp(candidate+i,control+i,4)!=0;
        nonfinite+=!isfinite(candidate[i]);
    }
    printf("{\"event\":\"HC_fused_prefill_diagnostic\",\"tokens\":%u,"
        "\"reference_seconds\":%.9f,\"fused_seconds\":%.9f,\"speedup\":%.6f,"
        "\"changed\":%zu,\"max_abs_delta\":%.9g,\"nonfinite\":%zu,"
        "\"original_model\":false,\"quality_gate\":false}\n",
        tokens,reference,fused,reference/fused,changed,peak_delta,nonfinite);fflush(stdout);
    CHECK(!nonfinite);
    free(x);free(control);free(candidate);free(fn);free(scale);free(base);free(norm);
}
static int hc_fused_prefill_diagnostic(void) {
    CHECK(lie_glm53_gpu_open(&gpu,&error)==LIE_OK);
    hc_fused_case(1);hc_fused_case(5);hc_fused_case(17);hc_fused_case(2048);
    CHECK(lie_glm53_gpu_close(&gpu,&error)==LIE_OK);
    printf("{\"event\":\"HC_fused_prefill_summary\",\"checks\":%zu}\n",checks);
    return 0;
}
#endif
