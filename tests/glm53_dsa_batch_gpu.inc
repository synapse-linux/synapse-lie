/* SPDX-License-Identifier: MIT */
/* Existing synthetic DSA GPU fixture only: original token-wise operations vs
 * whole/split suffix state/output bytes, plus future-data exclusion.
 * This is not a model forward/benchmark or an independent attention oracle.
 * Compiled preparation never confers GPU admission or numerical acceptance. */
enum {
    DS_LATENT,DS_POOL,DS_TAIL,DS_SCORES,DS_SELECTED,DS_OUT,
    DS_KV,DS_RAW,DS_GATE,DS_QUERY,DS_IW,DS_LOW,DS_NORM,DS_BIAS,DS_APE,DS_FIELDS,
    DS_GUARD=64
};
typedef struct dsa_guard {
    lie_glm53_gpu_buffer *root,*body;
    size_t bytes;
} dsa_guard;
static dsa_guard dsa_buffer(size_t n,const void *data) {
    unsigned char guard[DS_GUARD];memset(guard,0xa5,sizeof(guard));
    dsa_guard b={alloc(n+2*DS_GUARD,NULL),NULL,n};
    lie_glm53_gpu_buffer *tail=NULL;
    CHECK(lie_glm53_gpu_write(gpu,b.root,guard,DS_GUARD,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_view(gpu,b.root,DS_GUARD,n,&b.body,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_view(gpu,b.root,DS_GUARD+n,DS_GUARD,&tail,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_write(gpu,tail,guard,DS_GUARD,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_write(gpu,b.body,data,n,&error)==LIE_OK);
    return b;
}
static void dsa_guards(dsa_guard b) {
    unsigned char actual[DS_GUARD],expected[DS_GUARD];memset(expected,0xa5,sizeof(expected));
    lie_glm53_gpu_buffer *tail=NULL;
    CHECK(lie_glm53_gpu_read(gpu,b.root,actual,DS_GUARD,&error)==LIE_OK);
    CHECK(!memcmp(actual,expected,sizeof(actual)));
    CHECK(lie_glm53_gpu_view(gpu,b.root,DS_GUARD+b.bytes,DS_GUARD,&tail,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_read(gpu,tail,actual,DS_GUARD,&error)==LIE_OK);
    CHECK(!memcmp(actual,expected,sizeof(actual)));
}
static void dsa_equal(dsa_guard a,dsa_guard b,unsigned char *x,unsigned char *y) {
    CHECK(a.bytes==b.bytes);
    CHECK(lie_glm53_gpu_read(gpu,a.body,x,a.bytes,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_read(gpu,b.body,y,b.bytes,&error)==LIE_OK);
    CHECK(!memcmp(x,y,a.bytes));dsa_guards(a);dsa_guards(b);
}
static void dsa_batch_call(dsa_guard *f,unsigned pos,unsigned tokens,unsigned cap,
    unsigned offset,lie_glm53_gpu_buffer *tail_history) {
    lie_glm53_gpu_buffer *b[GB_BUFFERS]={0};
    const unsigned fields[]={DS_SCORES,DS_SELECTED,DS_OUT,DS_KV,DS_RAW,DS_GATE,
        DS_QUERY,DS_IW,DS_LOW};
    const unsigned buffers[]={GB_SCORES,GB_SELECTED,GB_ATTENDED,GB_KV_NORM,
        GB_INDEX_RAW,GB_INDEX_GATE,GB_INDEX_Q,GB_INDEX_WEIGHTS,GB_Q_LOW};
    const size_t widths[]={(cap/4?cap/4:1)*4ull,2051*4ull,32768*4ull,
        512*4ull,128*4ull,128*4ull,4096*4ull,32*4ull,32768*4ull};
    for(unsigned i=0;i<9;++i)
        CHECK(lie_glm53_gpu_view(gpu,f[fields[i]].body,(size_t)offset*widths[i],
            (size_t)tokens*widths[i],&b[buffers[i]],&error)==LIE_OK);
    CHECK(lie_glm53_gpu_scope_begin(gpu,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_dsa_batch(gpu,b,f[DS_LATENT].body,f[DS_POOL].body,
        f[DS_TAIL].body,tail_history,f[DS_NORM].body,f[DS_BIAS].body,f[DS_APE].body,
        pos,tokens,cap,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_scope_end(gpu,&error)==LIE_OK);
}
static void dsa_batch_state_case(unsigned cap,unsigned pos,unsigned tokens,
    unsigned split,float amplitude,int nonfinite_low,int nonfinite_index) {
    CHECK(lie_glm53_gpu_close(&gpu,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_open(&gpu,&error)==LIE_OK);
    fprintf(stderr,"DSA batch state: capacity%u position%u tokens%u split%u amplitude%.9g nonfinite-low%d nonfinite-index%d\n",
        cap,pos,tokens,split,amplitude,nonfinite_low,nonfinite_index);
    const size_t rows=cap/4?cap/4:1;
    const size_t sizes[]={cap*1024ull,rows*256,4096,rows*tokens*4,
        (size_t)tokens*2051*4,(size_t)tokens*32768*4,(size_t)tokens*512*4,
        (size_t)tokens*128*4,(size_t)tokens*128*4,(size_t)tokens*4096*4,
        (size_t)tokens*32*4,(size_t)tokens*32768*4,512,512,1024};
    unsigned char *host[DS_FIELDS]={0};
    dsa_guard f[3][DS_FIELDS];
    lie_glm53_gpu_buffer *tail_history=NULL,*tail_history_rows[3]={0};
    size_t largest=0;
    for(unsigned i=0;i<DS_FIELDS;++i) {
        host[i]=malloc(sizes[i]);CHECK(host[i]);memset(host[i],0xa5,sizes[i]);
        if(sizes[i]>largest)largest=sizes[i];
    }
    unsigned char *actual=malloc(largest),*other=malloc(largest);
    CHECK(actual && other);
    for(unsigned row=0;row<pos;++row)for(unsigned d=0;d<512;++d)
        ((uint16_t *)host[DS_LATENT])[(size_t)row*512+d]=
            half_encode(value(row*512+d+19)*amplitude/7);
    for(unsigned row=0;row<pos/4;++row)for(unsigned d=0;d<128;++d)
        ((uint16_t *)host[DS_POOL])[(size_t)row*128+d]=half_encode(value(row*128+d+31));
    for(unsigned d=0;d<1024;++d)((float *)host[DS_TAIL])[d]=1+value(d+51);
    for(unsigned token=0;token<tokens;++token) {
        unsigned absolute=pos+token;
        for(unsigned d=0;d<512;++d)
            ((float *)host[DS_KV])[(size_t)token*512+d]=value(absolute*512+d+61)*amplitude;
        for(unsigned d=0;d<128;++d) {
            ((float *)host[DS_RAW])[(size_t)token*128+d]=value(absolute*97+d+71)*amplitude*3;
            ((float *)host[DS_GATE])[(size_t)token*128+d]=value(absolute*83+d+81)*2;
        }
        for(unsigned d=0;d<4096;++d)
            ((float *)host[DS_QUERY])[(size_t)token*4096+d]=value(absolute*17+d+91)/5;
        for(unsigned d=0;d<32;++d)
            ((float *)host[DS_IW])[(size_t)token*32+d]=value(absolute*13+d+101);
        for(unsigned d=0;d<32768;++d)
            ((float *)host[DS_LOW])[(size_t)token*32768+d]=value(absolute*23+d+111)/8;
    }
    for(unsigned d=0;d<128;++d) {
        ((float *)host[DS_NORM])[d]=1+value(d+121)/5;
        ((float *)host[DS_BIAS])[d]=value(d+131)*amplitude/5;
    }
    if(nonfinite_low)for(unsigned token=0;token<tokens;++token)
        for(unsigned head=0;head<6;++head)if(head==0 || head>=3)
            for(unsigned d=0;d<512;++d)
                ((float *)host[DS_LOW])[((size_t)token*64+head)*512+d]=NAN;
    if(nonfinite_index)for(unsigned token=0;token<tokens;++token) {
        for(unsigned d=0;d<128;++d)
            ((float *)host[DS_QUERY])[((size_t)token*32+3)*128+d]=NAN;
        ((float *)host[DS_IW])[(size_t)token*32+6]=NAN;
    }
    for(unsigned d=0;d<512;++d) {
        float v=value(d+141);uint32_t bits;memcpy(&bits,&v,4);
        ((uint16_t *)host[DS_APE])[d]=(uint16_t)(bits>>16);
    }
    for(unsigned variant=0;variant<3;++variant)for(unsigned i=0;i<DS_FIELDS;++i)
        f[variant][i]=dsa_buffer(sizes[i],host[i]);
    if(tokens<=3) {
        CHECK(lie_glm53_gpu_alloc(gpu,(size_t)tokens*1024*sizeof(float),
            &tail_history,&error)==LIE_OK);
        for(unsigned token=0;token<tokens;++token)
            CHECK(lie_glm53_gpu_view(gpu,tail_history,(size_t)token*1024*sizeof(float),
                1024*sizeof(float),&tail_history_rows[token],&error)==LIE_OK);
    }
    /* Validate every late-typed view before any latent/pool/tail mutation. */
    lie_glm53_gpu_buffer *b[GB_BUFFERS]={0};
    const unsigned fields[]={DS_SCORES,DS_SELECTED,DS_OUT,DS_KV,DS_RAW,DS_GATE,
        DS_QUERY,DS_IW,DS_LOW};
    const unsigned buffers[]={GB_SCORES,GB_SELECTED,GB_ATTENDED,GB_KV_NORM,
        GB_INDEX_RAW,GB_INDEX_GATE,GB_INDEX_Q,GB_INDEX_WEIGHTS,GB_Q_LOW};
    for(unsigned i=0;i<9;++i)b[buffers[i]]=f[0][fields[i]].body;
    lie_glm53_gpu_buffer *all[DS_FIELDS];
    for(unsigned i=0;i<DS_FIELDS;++i)all[i]=f[0][i].body;
    for(unsigned invalid=0;invalid<DS_FIELDS;++invalid) {
        lie_glm53_gpu_buffer *bad=NULL,*saved=all[invalid];
        CHECK(lie_glm53_gpu_view(gpu,f[0][invalid].root,DS_GUARD+1,
            sizes[invalid],&bad,&error)==LIE_OK);
        all[invalid]=bad;
        for(unsigned i=0;i<9;++i)b[buffers[i]]=all[fields[i]];
        CHECK(lie_glm53_gpu_dsa_batch(gpu,b,all[DS_LATENT],all[DS_POOL],all[DS_TAIL],
            NULL,all[DS_NORM],all[DS_BIAS],all[DS_APE],pos,tokens,cap,&error)==LIE_INVALID);
        all[invalid]=saved;
    }
    for(unsigned i=0;i<9;++i)b[buffers[i]]=all[fields[i]];
    lie_glm53_gpu_buffer *saved=b[GB_INDEX_GATE];b[GB_INDEX_GATE]=b[GB_INDEX_RAW];
    CHECK(lie_glm53_gpu_dsa_batch(gpu,b,all[DS_LATENT],all[DS_POOL],all[DS_TAIL],
        NULL,all[DS_NORM],all[DS_BIAS],all[DS_APE],pos,tokens,cap,&error)==LIE_INVALID);
    b[GB_INDEX_GATE]=saved;
    CHECK(lie_glm53_gpu_dsa_batch(gpu,b,all[DS_LATENT],all[DS_POOL],all[DS_TAIL],
        NULL,all[DS_NORM],all[DS_BIAS],all[DS_APE],cap,tokens,cap,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_dsa_batch(gpu,b,all[DS_LATENT],all[DS_POOL],all[DS_TAIL],
        NULL,all[DS_NORM],all[DS_BIAS],all[DS_APE],pos,2049,cap,&error)==LIE_INVALID);
    for(unsigned i=0;i<DS_FIELDS;++i) {
        CHECK(lie_glm53_gpu_read(gpu,f[0][i].body,actual,sizes[i],&error)==LIE_OK);
        CHECK(!memcmp(actual,host[i],sizes[i]));dsa_guards(f[0][i]);
    }
    dsa_batch_call(f[0],pos,tokens,cap,0,tail_history);
    unsigned begin=0;
    while(begin<tokens) {
        unsigned n=begin?tokens-begin:(split?split:tokens);
        dsa_batch_call(f[1],pos+begin,n,cap,begin,NULL);
        for(unsigned token=begin;token<begin+n;++token) {
            lie_glm53_gpu_buffer *row[9];
            const size_t widths[]={rows*4,2051*4ull,32768*4ull,512*4ull,128*4ull,
                128*4ull,4096*4ull,32*4ull,32768*4ull};
            for(unsigned i=0;i<9;++i)
                CHECK(lie_glm53_gpu_view(gpu,f[2][fields[i]].body,
                    (size_t)token*widths[i],widths[i],&row[i],&error)==LIE_OK);
            unsigned absolute=pos+token;
            CHECK(lie_glm53_gpu_store_latent(gpu,f[2][DS_LATENT].body,row[3],
                absolute,cap,&error)==LIE_OK);
            CHECK(lie_glm53_gpu_pool(gpu,f[2][DS_POOL].body,f[2][DS_TAIL].body,row[4],
                row[5],f[2][DS_NORM].body,f[2][DS_BIAS].body,f[2][DS_APE].body,
                absolute,cap,&error)==LIE_OK);
            CHECK(lie_glm53_gpu_index(gpu,row[1],row[0],f[2][DS_POOL].body,row[6],
                row[7],absolute+1,cap,&error)==LIE_OK);
            CHECK(lie_glm53_gpu_latent_attention(gpu,row[2],row[8],f[2][DS_LATENT].body,
                row[1],absolute+1,cap,&error)==LIE_OK);
            if(tail_history) {
                CHECK(lie_glm53_gpu_read(gpu,tail_history_rows[token],actual,
                    1024*sizeof(float),&error)==LIE_OK);
                CHECK(lie_glm53_gpu_read(gpu,f[2][DS_TAIL].body,other,
                    1024*sizeof(float),&error)==LIE_OK);
                CHECK(!memcmp(actual,other,1024*sizeof(float)));
            }
        }
        /* Compare every persistent cache byte after each resumed chunk. */
        for(unsigned i=DS_LATENT;i<=DS_TAIL;++i)dsa_equal(f[1][i],f[2][i],actual,other);
        begin+=n;
    }
    for(unsigned i=0;i<DS_FIELDS;++i) {
        dsa_equal(f[0][i],f[1][i],actual,other);
        dsa_equal(f[0][i],f[2][i],actual,other);
        if(i>=DS_KV) {
            CHECK(!memcmp(actual,host[i],sizes[i]));
        }
    }
    CHECK(lie_glm53_gpu_read(gpu,f[0][DS_LATENT].body,actual,sizes[DS_LATENT],
        &error)==LIE_OK);
    for(unsigned token=0;token<tokens;++token)for(unsigned d=0;d<512;++d)
        CHECK(((uint16_t *)actual)[(size_t)(pos+token)*512+d]==
            half_encode(((float *)host[DS_KV])[(size_t)token*512+d]));
    CHECK(lie_glm53_gpu_read(gpu,f[0][DS_OUT].body,actual,sizes[DS_OUT],&error)==LIE_OK);
    for(size_t i=0;i<sizes[DS_OUT]/4;++i)CHECK(isfinite(((float *)actual)[i]));
    if(tokens>1) {
        /* Reset one whole-suffix candidate, alter only future rows, then demand
         * identical first-query scores, selected order and attended output.
         * State after the altered suffix is intentionally not compared. */
        float *first_output=malloc(32768*4);int32_t *first_ids=malloc(2051*4);
        unsigned char *first_scores=malloc(rows*4);CHECK(first_output && first_ids && first_scores);
        CHECK(lie_glm53_gpu_read(gpu,f[0][DS_OUT].body,first_output,32768*4,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_read(gpu,f[0][DS_SELECTED].body,first_ids,2051*4,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_read(gpu,f[0][DS_SCORES].body,first_scores,rows*4,&error)==LIE_OK);
        for(unsigned i=0;i<DS_FIELDS;++i)
            CHECK(lie_glm53_gpu_write(gpu,f[0][i].body,host[i],sizes[i],&error)==LIE_OK);
        const size_t widths[]={512,128,128,4096,32,32768};
        for(unsigned i=DS_KV;i<=DS_LOW;++i) {
            float *data=(float *)host[i];
            size_t width=widths[i-DS_KV];
            for(unsigned token=1;token<tokens;++token)for(size_t d=0;d<width;++d)
                data[(size_t)token*width+d]+=value((unsigned)d+token*29+151)*2;
            CHECK(lie_glm53_gpu_write(gpu,f[0][i].body,host[i],sizes[i],&error)==LIE_OK);
        }
        dsa_batch_call(f[0],pos,tokens,cap,0,NULL);
        CHECK(lie_glm53_gpu_read(gpu,f[0][DS_OUT].body,actual,32768*4,&error)==LIE_OK);
        CHECK(!memcmp(actual,first_output,32768*4));
        CHECK(lie_glm53_gpu_read(gpu,f[0][DS_SELECTED].body,actual,2051*4,&error)==LIE_OK);
        CHECK(!memcmp(actual,first_ids,2051*4));
        CHECK(lie_glm53_gpu_read(gpu,f[0][DS_SCORES].body,actual,rows*4,&error)==LIE_OK);
        CHECK(!memcmp(actual,first_scores,rows*4));
        for(unsigned i=0;i<DS_FIELDS;++i)dsa_guards(f[0][i]);
        free(first_output);free(first_ids);free(first_scores);
    }
    printf("{\"capacity\":%u,\"position\":%u,\"tokens\":%u,\"split\":%u,"
        "\"amplitude\":%.9g,\"nonfinite_low\":%s,\"nonfinite_index\":%s,"
        "\"original_gpu_full_state_output_bytes\":true,\"future_exclusion\":%s,"
        "\"original_weights\":false,\"model_forward\":false,\"bench\":false,\"pass\":true}\n",
        cap,pos,tokens,split,amplitude,nonfinite_low?"true":"false",
        nonfinite_index?"true":"false",tokens>1?"true":"false");
    for(unsigned i=0;i<DS_FIELDS;++i)free(host[i]);
    free(actual);free(other);
}
static void dsa_batch_states(void) {
    const unsigned cases[][4]={
        {3,0,1,0},{7,0,7,3},{16,1,7,3},{16,2,7,1},{16,3,7,1},
        {2052,2047,5,1},{2060,2051,7,3},{2060,2052,7,1},
        {4096,2047,17,7},{65544,65536,7,3},{131084,131067,17,7},
        {2048,0,2048,1025}
    };
    for(unsigned i=0;i<sizeof(cases)/sizeof(cases[0]);++i)
        dsa_batch_state_case(cases[i][0],cases[i][1],cases[i][2],cases[i][3],1.0f,0,0);
    dsa_batch_state_case(16,1,7,3,0x1p-21f,0,0); /* near-zero/subnormal latent storage */
    /* One invalid/finite, finite/invalid and both-invalid head pair. Original
     * behavior zeros only the non-finite-maximum head; paired barriers must
     * still complete and the independent head must retain its output. */
    dsa_batch_state_case(16,3,3,1,1.0f,1,0);
    /* Original non-finite score/selection behavior remains a byte control. */
    dsa_batch_state_case(2060,2051,3,1,1.0f,0,1);
}
