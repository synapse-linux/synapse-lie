/* SPDX-License-Identifier: MIT */
/* Existing numerical fixture. Synthetic original F32 router matrices remain
 * mapped read-only; their combined extent exceeds GPU MALL. Compare complete
 * GPU arrays, sampled independent FP64 dots and sampled top-eight routes. */
static size_t router_outside,router_fp64_outside,router_route_changes,router_samples;
static void router_top8(const float *row,unsigned *ids) {
    for(unsigned i=0;i<8;++i)ids[i]=288;
    for(unsigned i=0;i<288;++i) {
        unsigned at=8;
        for(unsigned j=0;j<8;++j)
            if(ids[j]==288 || row[i]>row[ids[j]] ||
                (row[i]==row[ids[j]] && i<ids[j])) {at=j;break;}
        if(at<8) {
            for(unsigned j=7;j>at;--j)ids[j]=ids[j-1];
            ids[at]=i;
        }
    }
}
static void router_case(unsigned n,unsigned banks) {
    mmq_new_context();
    enum {K=4096,M=288};
    const size_t single=(size_t)K*M*4,wb=single*banks,xb=(size_t)n*K*4,yb=(size_t)n*M*4;
    float *weights=mmap(NULL,wb,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    CHECK(weights!=MAP_FAILED);
    float *x=malloc(xb);CHECK(x);
    for(size_t i=0;i<wb/4;++i) {
        uint32_t v=(uint32_t)i*747796405u+2891336453u;v=(v>>((v>>28)+4))^v;
        weights[i]=((int)(v&0xffff)-32768)*0.00000025f;
    }
    for(size_t i=0;i<xb/4;++i) {
        uint32_t v=(uint32_t)i*277803737u+72460117u;v^=v>>13;
        x[i]=((int)(v&0xffff)-32768)*0.00003125f;
        if((i/K)%31==0)x[i]=0;
    }
    CHECK(mprotect(weights,wb,PROT_READ)==0);
    lie_glm53_gpu_buffer *allw=NULL;
    CHECK(lie_glm53_gpu_register(gpu,weights,wb,&allw,&error)==LIE_OK);
    mmq_guard dx=mmq_buffer(xb,x),a=mmq_buffer(yb,NULL),b=mmq_buffer(yb,NULL);
    lie_glm53_gpu_buffer *w=NULL,*shortw=NULL,*shortx=NULL,*shortout=NULL,*unaligned=NULL;
    CHECK(lie_glm53_gpu_view(gpu,allw,0,single,&w,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_view(gpu,allw,0,single-4,&shortw,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_view(gpu,dx.body,0,xb-4,&shortx,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_view(gpu,b.body,0,yb-4,&shortout,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_view(gpu,dx.root,MMQ_GUARD+4,xb,&unaligned,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_router_matrix(gpu,b.body,shortw,K,M,dx.body,n,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_router_matrix(gpu,b.body,w,K,M,shortx,n,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_router_matrix(gpu,shortout,w,K,M,dx.body,n,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_router_matrix(gpu,b.body,w,K,M,unaligned,n,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_router_matrix(gpu,dx.body,w,K,M,dx.body,n,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_router_matrix(gpu,b.body,w,K,287,dx.body,n,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_router_matrix(gpu,b.body,w,K,M,dx.body,0,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_router_matrix(gpu,b.body,w,K,M,dx.body,2049,&error)==LIE_INVALID);
    mmq_sentinel(a);mmq_sentinel(b);
    double original_seconds=0,candidate_seconds=0,max_delta=0,relative_sum=0,control_sum=0;
    size_t changed=0,outside=0,fp64_outside=0,routes_changed=0,sampled=0;
    for(unsigned bank=0;bank<banks;++bank) {
        CHECK(lie_glm53_gpu_view(gpu,allw,bank*single,single,&w,&error)==LIE_OK);
        double start=hc_decode_clock();
        CHECK(lie_glm53_gpu_direct_batch(gpu,a.body,w,0,K,M,dx.body,n,&error)==LIE_OK);
        original_seconds+=hc_decode_clock()-start;
        start=hc_decode_clock();
        CHECK(lie_glm53_gpu_router_matrix(gpu,b.body,w,K,M,dx.body,n,&error)==LIE_OK);
        candidate_seconds+=hc_decode_clock()-start;
        float *reference=(float *)mmq_read(a),*actual=(float *)mmq_read(b);
        for(size_t i=0;i<yb/4;++i) {
            CHECK(isfinite(actual[i]) && isfinite(reference[i]));
            double delta=fabs((double)actual[i]-reference[i]);
            if(delta>max_delta)max_delta=delta;
            relative_sum+=delta*delta;control_sum+=(double)reference[i]*reference[i];
            changed+=memcmp(actual+i,reference+i,4)!=0;
            outside+=delta>8e-5+5e-5*fabs(reference[i]);
        }
        unsigned row_samples=n<64?n:64;
        for(unsigned j=0;j<row_samples;++j) {
            unsigned token=row_samples==n?j:j*(n-1)/(row_samples-1);
            unsigned baseline[8],candidate[8];
            router_top8(reference+(size_t)token*M,baseline);
            router_top8(actual+(size_t)token*M,candidate);
            routes_changed+=memcmp(baseline,candidate,sizeof(baseline))!=0;
            unsigned row=(j*73+bank*19)%M;double expected=0;
            const float *wr=weights+(size_t)bank*K*M+(size_t)row*K;
            for(unsigned i=0;i<K;++i)expected+=(double)wr[i]*x[(size_t)token*K+i];
            fp64_outside+=fabs((double)actual[(size_t)token*M+row]-expected)>
                8e-5+5e-5*fabs(expected);
            ++sampled;
        }
        free(reference);free(actual);
    }
    mmq_unchanged(dx,x);mmq_guards(a);mmq_guards(b);
    printf("{\"event\":\"router_matrix\",\"tokens\":%u,\"banks\":%u,"
        "\"mapped_weight_bytes\":%zu,\"GPU_input_bytes\":%zu,\"outputs\":%zu,"
        "\"changed\":%zu,\"outside\":%zu,\"max_abs_delta\":%.17g,\"relative_l2\":%.17g,"
        "\"FP64_samples\":%zu,\"FP64_outside\":%zu,\"route_changed\":%zu,"
        "\"original_seconds\":%.9f,\"candidate_seconds\":%.9f,"
        "\"original_model\":false,\"canonical_performance\":false}\n",
        n,banks,wb,xb,(yb/4)*banks,changed,outside,max_delta,
        control_sum?sqrt(relative_sum/control_sum):0,sampled,fp64_outside,routes_changed,
        original_seconds,candidate_seconds);fflush(stdout);
    router_outside+=outside;router_fp64_outside+=fp64_outside;
    router_route_changes+=routes_changed;router_samples+=sampled;
    free(x);mmq_new_context();CHECK(munmap(weights,wb)==0);
}
static int router_matrix_comparisons(void) {
    CHECK(lie_glm53_gpu_open(&gpu,&error)==LIE_OK);
    router_case(1,1);router_case(17,1);router_case(2048,32);
    CHECK(lie_glm53_gpu_close(&gpu,&error)==LIE_OK);
    printf("{\"event\":\"router_matrix_summary\",\"checks\":%zu,"
        "\"outside\":%zu,\"FP64_samples\":%zu,\"FP64_outside\":%zu,"
        "\"route_changed\":%zu,\"pass\":%s}\n",checks,router_outside,
        router_samples,router_fp64_outside,router_route_changes,
        router_outside || router_fp64_outside || router_route_changes?"false":"true");
    return router_outside || router_fp64_outside || router_route_changes?1:0;
}
