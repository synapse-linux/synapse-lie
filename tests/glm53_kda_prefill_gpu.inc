/* SPDX-License-Identifier: MIT */
/* Included in the existing synthetic KDA GPU fixture, never a CTest entry.
 * Compare every output and persistent state byte to original token-wise GPU
 * execution, plus the existing independent double recurrence/tolerance.
 * Prepared only: compilation establishes neither GPU nor model acceptance. */
static int prefill_case(unsigned heads, unsigned tokens, unsigned split, int warm) {
    enum { GUARD=16 };
    lie_error error={{0}};
    lie_glm53_gpu *gpu=NULL;
    lie_glm53_gpu_buffer *root[2][GLM_KDA_BUFFERS]={{0}};
    lie_glm53_gpu_buffer *batch[2][GLM_KDA_BUFFERS]={{0}};
    lie_glm53_gpu_buffer *original[GLM_KDA_BUFFERS]={0};
    lie_glm53_gpu_buffer *conv_history=NULL,*state_history=NULL;
    lie_glm53_gpu_buffer *conv_history_rows[3]={0},*state_history_rows[3]={0};
    float *host[GLM_KDA_BUFFERS]={0};
    float *actual=NULL,*other=NULL,*control_out=NULL;
    double *conv=NULL,*state=NULL,*expected=NULL;
    int failed=0;
    const size_t p=(size_t)heads*D,a=p*tokens;
    const size_t count[GLM_KDA_BUFFERS]={a,9*p,128*p,a,a,a,a,
        (size_t)heads*tokens,a,4*p,4*p,4*p,heads,p,D};
    const size_t one[GLM_KDA_BUFFERS]={p,9*p,128*p,p,p,p,p,heads,
        p,4*p,4*p,4*p,heads,p,D};
    size_t largest=0;
    for (unsigned i=0;i<GLM_KDA_BUFFERS;++i) {
        if (count[i]>largest) largest=count[i];
        host[i]=malloc((count[i]+2*GUARD)*sizeof(float));
        CHECK(host[i]);
        memset(host[i],0xa5,(count[i]+2*GUARD)*sizeof(float));
        memset(host[i]+GUARD,0,count[i]*sizeof(float));
    }
    actual=malloc((largest+2*GUARD)*sizeof(float));
    other=malloc((largest+2*GUARD)*sizeof(float));
    control_out=malloc(a*sizeof(float));
    conv=calloc(9*p,sizeof(double));
    state=calloc(128*p,sizeof(double));
    expected=calloc(p,sizeof(double));
    CHECK(actual && other && control_out && conv && state && expected);
    for (size_t i=0;i<9*p;++i)
        conv[i]=host[GLM_KDA_CONV][GUARD+i]=warm?(float)(sample(i,91)*0.3):0;
    for (size_t i=0;i<128*p;++i)
        state[i]=host[GLM_KDA_STATE][GUARD+i]=warm?(float)(sample(i,93)*0.05):0;
    for (unsigned kind=0;kind<3;++kind) for (size_t i=0;i<4*p;++i)
        host[GLM_KDA_Q_CONV+kind][GUARD+i]=(float)(0.1+sample(i,kind+31)*0.4);
    for (size_t i=0;i<p;++i)
        host[GLM_KDA_DT_BIAS][GUARD+i]=(float)(sample(i,41)*0.4);
    for (unsigned h=0;h<heads;++h)
        host[GLM_KDA_A_LOG][GUARD+h]=(float)(sample(h,53)*1.5);
    for (unsigned j=0;j<D;++j)
        host[GLM_KDA_OUT_NORM][GUARD+j]=(float)(1+sample(j,61)*0.5);
    for (unsigned token=0;token<tokens;++token)
        for (unsigned kind=GLM_KDA_Q;kind<=GLM_KDA_OUT_GATE;++kind) {
            const size_t width=kind==GLM_KDA_BETA?heads:p;
            for (size_t i=0;i<width;++i)
                host[kind][GUARD+(size_t)token*width+i]=
                    (float)(sample(i,kind*43+token)*1.7);
        }
    CHECK(lie_glm53_gpu_open(&gpu,&error)==LIE_OK);
    for (unsigned i=0;i<GLM_KDA_BUFFERS;++i) {
        for (unsigned variant=0;variant<2;++variant) {
            CHECK(lie_glm53_gpu_alloc(gpu,(count[i]+2*GUARD)*sizeof(float),
                &root[variant][i],&error)==LIE_OK);
            CHECK(lie_glm53_gpu_write(gpu,root[variant][i],host[i],
                (count[i]+2*GUARD)*sizeof(float),&error)==LIE_OK);
            CHECK(lie_glm53_gpu_view(gpu,root[variant][i],GUARD*sizeof(float),
                count[i]*sizeof(float),&batch[variant][i],&error)==LIE_OK);
        }
        CHECK(lie_glm53_gpu_alloc(gpu,one[i]*sizeof(float),&original[i],&error)==LIE_OK);
        CHECK(lie_glm53_gpu_write(gpu,original[i],host[i]+GUARD,
            one[i]*sizeof(float),&error)==LIE_OK);
    }
    const int capture_history=heads==64 && tokens<=3;
    if(capture_history) {
        CHECK(lie_glm53_gpu_alloc(gpu,(size_t)tokens*9*p*sizeof(float),
            &conv_history,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_alloc(gpu,(size_t)tokens*128*p*sizeof(float),
            &state_history,&error)==LIE_OK);
        for(unsigned token=0;token<tokens;++token) {
            CHECK(lie_glm53_gpu_view(gpu,conv_history,(size_t)token*9*p*sizeof(float),
                9*p*sizeof(float),&conv_history_rows[token],&error)==LIE_OK);
            CHECK(lie_glm53_gpu_view(gpu,state_history,(size_t)token*128*p*sizeof(float),
                128*p*sizeof(float),&state_history_rows[token],&error)==LIE_OK);
        }
    }
    /* Invalid inputs must leave every mutable buffer and both guards intact. */
    CHECK(lie_glm53_gpu_kda_prefill(gpu,NULL,NULL,NULL,heads,tokens,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_kda_prefill(gpu,batch[0],NULL,NULL,0,tokens,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_kda_prefill(gpu,batch[0],NULL,NULL,65,tokens,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_kda_prefill(gpu,batch[0],NULL,NULL,heads,0,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_kda_prefill(gpu,batch[0],NULL,NULL,heads,2049,&error)==LIE_INVALID);
    lie_glm53_gpu_buffer *saved=batch[0][GLM_KDA_K],*invalid=NULL;
    batch[0][GLM_KDA_K]=batch[0][GLM_KDA_Q];
    CHECK(lie_glm53_gpu_kda_prefill(gpu,batch[0],NULL,NULL,heads,tokens,&error)==LIE_INVALID);
    batch[0][GLM_KDA_K]=saved;
    CHECK(lie_glm53_gpu_view(gpu,root[0][GLM_KDA_K],GUARD*sizeof(float),
        (a-1)*sizeof(float),&invalid,&error)==LIE_OK);
    batch[0][GLM_KDA_K]=invalid;
    CHECK(lie_glm53_gpu_kda_prefill(gpu,batch[0],NULL,NULL,heads,tokens,&error)==LIE_INVALID);
    batch[0][GLM_KDA_K]=saved;
    saved=batch[0][GLM_KDA_OUT];
    CHECK(lie_glm53_gpu_view(gpu,root[0][GLM_KDA_OUT],(GUARD+1)*sizeof(float),
        a*sizeof(float),&invalid,&error)==LIE_OK);
    batch[0][GLM_KDA_OUT]=invalid;
    CHECK(lie_glm53_gpu_kda_prefill(gpu,batch[0],NULL,NULL,heads,tokens,&error)==LIE_INVALID);
    batch[0][GLM_KDA_OUT]=saved;
    for (unsigned i=0;i<GLM_KDA_BUFFERS;++i) {
        CHECK(lie_glm53_gpu_read(gpu,root[0][i],actual,
            (count[i]+2*GUARD)*sizeof(float),&error)==LIE_OK);
        CHECK(!memcmp(actual,host[i],(count[i]+2*GUARD)*sizeof(float)));
    }
    /* Whole suffix and resumed suffix share one frontier per layer. */
    CHECK(lie_glm53_gpu_kda_prefill(gpu,batch[0],conv_history,state_history,
        heads,tokens,&error)==LIE_OK);
    double peak_out=0,peak_state=0,peak_conv=0;
    unsigned begin=0;
    while (begin<tokens) {
        const unsigned n=begin?tokens-begin:(split?split:tokens);
        lie_glm53_gpu_buffer *chunk[GLM_KDA_BUFFERS];
        for (unsigned i=0;i<GLM_KDA_BUFFERS;++i) {
            chunk[i]=batch[1][i];
            if (i==GLM_KDA_OUT || (i>=GLM_KDA_Q && i<=GLM_KDA_OUT_GATE)) {
                const size_t width=i==GLM_KDA_BETA?heads:p;
                CHECK(lie_glm53_gpu_view(gpu,root[1][i],
                    (GUARD+(size_t)begin*width)*sizeof(float),
                    (size_t)n*width*sizeof(float),&chunk[i],&error)==LIE_OK);
            }
        }
        CHECK(lie_glm53_gpu_kda_prefill(gpu,chunk,NULL,NULL,heads,n,&error)==LIE_OK);
        for (unsigned token=begin;token<begin+n;++token) {
            float *row[GLM_KDA_BUFFERS];
            for (unsigned i=0;i<GLM_KDA_BUFFERS;++i) row[i]=host[i]+GUARD;
            for (unsigned i=GLM_KDA_Q;i<=GLM_KDA_OUT_GATE;++i) {
                const size_t width=i==GLM_KDA_BETA?heads:p;
                row[i]+=(size_t)token*width;
                CHECK(lie_glm53_gpu_write(gpu,original[i],row[i],
                    width*sizeof(float),&error)==LIE_OK);
            }
            reference(row,conv,state,expected,heads);
            CHECK(lie_glm53_gpu_kda(gpu,original,heads,&error)==LIE_OK);
            CHECK(lie_glm53_gpu_read(gpu,original[GLM_KDA_OUT],
                control_out+(size_t)token*p,p*sizeof(float),&error)==LIE_OK);
            CHECK(compare("original output",control_out+(size_t)token*p,
                expected,p,&peak_out));
            if(capture_history) {
                CHECK(lie_glm53_gpu_read(gpu,conv_history_rows[token],other,
                    9*p*sizeof(float),&error)==LIE_OK);
                CHECK(lie_glm53_gpu_read(gpu,original[GLM_KDA_CONV],actual,
                    9*p*sizeof(float),&error)==LIE_OK);
                CHECK(!memcmp(other,actual,9*p*sizeof(float)));
                CHECK(lie_glm53_gpu_read(gpu,state_history_rows[token],other,
                    128*p*sizeof(float),&error)==LIE_OK);
                CHECK(lie_glm53_gpu_read(gpu,original[GLM_KDA_STATE],actual,
                    128*p*sizeof(float),&error)==LIE_OK);
                CHECK(!memcmp(other,actual,128*p*sizeof(float)));
            }
        }
        for (unsigned i=GLM_KDA_CONV;i<=GLM_KDA_STATE;++i) {
            CHECK(lie_glm53_gpu_read(gpu,original[i],other,
                count[i]*sizeof(float),&error)==LIE_OK);
            CHECK(compare(i==GLM_KDA_CONV?"convolution":"recurrent",
                other,i==GLM_KDA_CONV?conv:state,count[i],
                i==GLM_KDA_CONV?&peak_conv:&peak_state));
            CHECK(lie_glm53_gpu_read(gpu,batch[1][i],actual,
                count[i]*sizeof(float),&error)==LIE_OK);
            CHECK(!memcmp(actual,other,count[i]*sizeof(float)));
        }
        CHECK(lie_glm53_gpu_read(gpu,batch[1][GLM_KDA_OUT],actual,
            a*sizeof(float),&error)==LIE_OK);
        CHECK(!memcmp(actual+(size_t)begin*p,control_out+(size_t)begin*p,
            (size_t)n*p*sizeof(float)));
        begin+=n;
    }
    for (unsigned i=0;i<GLM_KDA_BUFFERS;++i) {
        const size_t bytes=(count[i]+2*GUARD)*sizeof(float);
        CHECK(lie_glm53_gpu_read(gpu,root[0][i],actual,bytes,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_read(gpu,root[1][i],other,bytes,&error)==LIE_OK);
        CHECK(!memcmp(actual,other,bytes));
        CHECK(!memcmp(actual,host[i],GUARD*sizeof(float)));
        CHECK(!memcmp(actual+GUARD+count[i],host[i]+GUARD+count[i],
            GUARD*sizeof(float)));
        if (i>=GLM_KDA_BETA)
            CHECK(!memcmp(actual+GUARD,host[i]+GUARD,count[i]*sizeof(float)));
        if (i==GLM_KDA_OUT)
            CHECK(!memcmp(actual+GUARD,control_out,a*sizeof(float)));
    }
    printf("{\"heads\":%u,\"tokens\":%u,\"split\":%u,\"warm_state\":%s,"
        "\"original_gpu_full_bytes\":true,\"independent_output_max_abs\":%.17g,"
        "\"independent_state_max_abs\":%.17g,\"independent_conv_max_abs\":%.17g,"
        "\"state_history_rows\":%u,\"original_weights\":false,\"bench\":false,\"pass\":true}\n",
        heads,tokens,split,warm?"true":"false",peak_out,peak_state,peak_conv,
        capture_history?tokens:0);
cleanup:
    if (lie_glm53_gpu_close(&gpu,&error)!=LIE_OK) {
        fprintf(stderr,"GPU close: %s\n",error.message);
        failed=1;
    }
    for (unsigned i=0;i<GLM_KDA_BUFFERS;++i) free(host[i]);
    free(actual);free(other);free(control_out);
    free(conv);free(state);free(expected);
    return failed;
}
static int prefill_only(void) {
    const unsigned cases[][4]={
        {1,1,0,0},{1,3,0,1},{2,7,4,1},{64,1,0,1},{64,3,1,1},
        {64,7,3,1},{64,17,7,1},{64,33,17,1},{1,2048,1024,1}
    };
    for (unsigned i=0;i<sizeof(cases)/sizeof(cases[0]);++i)
        if (prefill_case(cases[i][0],cases[i][1],cases[i][2],(int)cases[i][3]))
            return 1;
    puts("Flash KDA prefill synthetic operator passes; no model or performance claim");
    return 0;
}
