/* SPDX-License-Identifier: MIT */
/* New Q8 dense operator cases in the existing numerical fixture. Independent
 * binary16/int8 preparation and FP64 dots, plus grouped/single GPU byte checks.
 * No original weights, CPU model forward, performance or quality acceptance. */
static size_t dense_outside,dense_pack_differences,dense_dots;
static void dense_observe(float actual,double expected) {
    double delta=fabs(actual-expected);CHECK(isfinite(actual) && isfinite(expected));
    if(delta>peak)peak=delta;
    if(delta>8e-5+5e-5*fabs(expected)) {
        if(dense_outside<5)fprintf(stderr,"Dense FP64: %.9g expected %.17g delta %.9g\n",
            actual,expected,delta);
        ++dense_outside;
    }
    ++dense_dots;
}
static float *dense_prepared(const lie_glm53_dense_plan *p,const float *input,
    const unsigned char *packed) {
    float *values=malloc(p->input_bytes);CHECK(values);
    unsigned k=p->columns,n=p->tokens;
    for(unsigned t=0;t<n;++t)for(unsigned b=0;b<k/32;++b) {
        float maximum=0;
        for(unsigned i=0;i<32;++i)maximum=fmaxf(maximum,fabsf(input[(size_t)t*k+b*32+i]));
        float scale=maximum/127.0f,inverse=scale?1.0f/scale:0;
        size_t tile=((size_t)(t/16)*(k/32)+b)*576;
        if(p->mode!=LIE_GLM53_DENSE_F16) {
            float got;memcpy(&got,packed+tile+512+(t%16)*4,4);
            if(memcmp(&got,&scale,4))++dense_pack_differences;
        }
        for(unsigned i=0;i<32;++i) {
            size_t at=(size_t)t*k+b*32+i;float expected,actual;
            if(p->mode==LIE_GLM53_DENSE_F16) {
                expected=(float)mmq_test_half_round(input[at]);
                actual=(float)mmq_test_half(word16(packed+at*2));
            } else {
                int code=(int)roundf(input[at]*inverse);
                unsigned char byte=packed[tile+(i/16)*256+(t%16)*16+i%16];
                int got=byte>127?(int)byte-256:(int)byte;
                expected=(float)code*scale;actual=(float)got*scale;
                if(got!=code)++dense_pack_differences;
            }
            if(p->mode==LIE_GLM53_DENSE_F16 && actual!=expected)++dense_pack_differences;
            values[at]=expected;
        }
    }
    return values;
}
static void dense_map_refusals(const lie_glm53_dense_plan *p,mmq_guard scratch,
    mmq_guard x,const lie_glm53_dense_projection *group) {
    lie_glm53_mmq_routes rp;
    CHECK(lie_glm53_mmq_routes_make(1,8,8,&rp,&error)==LIE_OK);
    size_t bytes=rp.bytes;
    const size_t extents[]={p->scratch_bytes,p->input_bytes,p->output_bytes,p->weight_bytes};
    for(unsigned i=0;i<4;++i)if(bytes<extents[i])bytes=extents[i];
    mmq_guard maps=mmq_buffer(bytes,NULL);int32_t ids[8]={0,1,2,3,4,5,6,7};
    mmq_guard did=mmq_buffer(sizeof(ids),ids);lie_glm53_gpu_routes_ticket ticket;
    CHECK(lie_glm53_gpu_routes_begin(gpu,maps.body,did.body,1,8,8,&ticket,&error)==LIE_OK);
    unsigned char *before=mmq_read(maps);
    for(unsigned i=0;i<4;++i) {
        lie_glm53_dense_projection bad[2]={group[0],group[1]};
        if(i==2)bad[1].out=maps.body;
        if(i==3)bad[1].weights=maps.body;
        CHECK(lie_glm53_gpu_qwen_dense(gpu,p,i==0?maps.body:scratch.body,
            i==1?maps.body:x.body,bad,2,&error)==LIE_INVALID);
        mmq_unchanged(maps,before);
    }
    CHECK(lie_glm53_gpu_routes_end(gpu,&ticket,&error)==LIE_OK);
    free(before);mmq_unchanged(did,ids);
}
static void dense_case(unsigned k,unsigned m,unsigned n) {
    mmq_new_context();lie_glm53_dense_plan p;
    CHECK(lie_glm53_dense_plan_make(k,m,n,&p,&error)==LIE_OK);
    const char *mode=p.mode==LIE_GLM53_DENSE_F16?"F16":
        p.mode==LIE_GLM53_DENSE_I8_BK4?"I8-BK4":"I8";
    fprintf(stderr,"Dense Q8: K%u M%u T%u mode%s\n",k,m,n,mode);
    size_t prior_outside=dense_outside,prior_pack=dense_pack_differences,prior_dots=dense_dots;
    float *input=malloc(p.input_bytes);CHECK(input);
    for(size_t i=0;i<p.input_bytes/4;++i)
        input[i]=(i/32)%37==0?0:value((unsigned)i)*((i/32)%3==0?0.03125f:1.0f);
    mmq_guard x=mmq_buffer(p.input_bytes,input),scratch=mmq_buffer(p.scratch_bytes,NULL);
    mmq_guard single=mmq_buffer(p.output_bytes,NULL),other_scratch=mmq_buffer(p.scratch_bytes,NULL);
    mmq_guard weights[2],outputs[2];unsigned char *host_weights[2];
    lie_glm53_dense_projection group[2];
    for(unsigned i=0;i<2;++i) {
        host_weights[i]=mmq_weights(8,k,m,1);
        weights[i]=mmq_buffer(p.weight_bytes,host_weights[i]);
        outputs[i]=mmq_buffer(p.output_bytes,NULL);
        group[i]=(lie_glm53_dense_projection){outputs[i].body,weights[i].body};
    }
    CHECK(lie_glm53_gpu_scope_begin(gpu,&error)==LIE_OK);
    lie_glm53_dense_projection bad[2]={group[0],group[1]};
    lie_glm53_gpu_buffer *short_weight=NULL,*unaligned=NULL,*short_scratch=NULL;
    CHECK(lie_glm53_gpu_view(gpu,weights[1].body,0,p.weight_bytes-2,&short_weight,&error)==LIE_OK);
    bad[1].weights=short_weight;
    CHECK(lie_glm53_gpu_qwen_dense(gpu,&p,scratch.body,x.body,bad,2,&error)==LIE_INVALID);
    bad[1]=group[1];bad[1].out=group[0].out;
    CHECK(lie_glm53_gpu_qwen_dense(gpu,&p,scratch.body,x.body,bad,2,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_view(gpu,outputs[1].root,MMQ_GUARD+1,p.output_bytes,&unaligned,&error)==LIE_OK);
    bad[1]=group[1];bad[1].out=unaligned;
    CHECK(lie_glm53_gpu_qwen_dense(gpu,&p,scratch.body,x.body,bad,2,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_view(gpu,scratch.body,0,p.scratch_bytes-16,&short_scratch,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_qwen_dense(gpu,&p,short_scratch,x.body,group,2,&error)==LIE_INVALID);
    if(k==128 && m==68 && n==1)dense_map_refusals(&p,scratch,x,group);
    mmq_sentinel(scratch);mmq_sentinel(outputs[0]);mmq_sentinel(outputs[1]);
    CHECK(lie_glm53_gpu_qwen_dense(gpu,&p,scratch.body,x.body,group,2,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_scope_end(gpu,&error)==LIE_OK);
    unsigned char *packed=mmq_read(scratch);
    float *prepared=dense_prepared(&p,input,packed);
    for(unsigned which=0;which<2;++which) {
        float *actual=(float *)mmq_read(outputs[which]);
        lie_glm53_dense_projection separate={single.body,weights[which].body};
        CHECK(lie_glm53_gpu_qwen_dense(gpu,&p,other_scratch.body,x.body,&separate,1,&error)==LIE_OK);
        unsigned char *control=mmq_read(single);CHECK(!memcmp(actual,control,p.output_bytes));
        mmq_unchanged(other_scratch,packed);
        for(size_t i=0;i<p.output_bytes/4;++i)CHECK(isfinite(actual[i]));
        const size_t samples=p.output_bytes/4<=10000?p.output_bytes/4:68;
        for(size_t j=0;j<samples;++j) {
            size_t index=samples==p.output_bytes/4?j:j*(p.output_bytes/4-1)/(samples-1);
            size_t t=index/m,row=index%m;double expected=0;
            const unsigned char *w=host_weights[which]+row*stride(8,k);
            for(unsigned i=0;i<k;++i) {
                double weight=decode(w,8,i);
            if(p.mode==LIE_GLM53_DENSE_F16)weight=mmq_test_half_round(weight);
                expected+=weight*prepared[t*k+i];
            }
            dense_observe(actual[index],expected);
        }
        mmq_unchanged(weights[which],host_weights[which]);
        free(actual);free(control);free(host_weights[which]);
    }
    mmq_unchanged(x,input);mmq_guards(scratch);
    printf("{\"event\":\"dense_q8_case\",\"columns\":%u,\"rows\":%u,\"tokens\":%u,"
        "\"mode\":\"%s\",\"group_single_full_bytes_equal\":true,\"finite_outputs\":true,"
        "\"independent_preparation_differences\":%zu,\"FP64_dots\":%zu,\"FP64_outside\":%zu}\n",
        k,m,n,mode,dense_pack_differences-prior_pack,
        dense_dots-prior_dots,dense_outside-prior_outside);fflush(stdout);
    free(input);free(prepared);free(packed);mmq_new_context();
}
static void dense_comparisons(void) {
    dense_case(128,68,1);       /* Scalar tiled quantizer, ragged rows. */
    dense_case(256,132,17);     /* Vec4 quantizer, token and row tails. */
    dense_case(128,68,97);      /* Narrow I8 wide-token geometry. */
    dense_case(32,2052,3);      /* F16 short tile and row/K tails. */
    dense_case(128,2052,97);    /* F16 wide tile and tails. */
    dense_case(4096,4096,2048); /* Actual dense/shared Q8 I8 geometry. */
    dense_case(4096,8192,2048); /* Kyojin shape-selected I8 BK4 candidate. */
    dense_case(8192,4096,2048); /* Kyojin shape-selected I8 BK4 candidate. */
    dense_case(128,8192,2048);  /* Actual low-rank F16 geometry. */
    dense_case(1536,16384,2048);/* Actual DSA query F16 geometry. */
}
static void dense_wide_comparison(void) {
    dense_case(16384,4096,2048);/* Original Q8 attention output projection. */
}
