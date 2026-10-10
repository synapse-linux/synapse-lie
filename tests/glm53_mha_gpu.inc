/* SPDX-License-Identifier: MIT */
/* Synthetic original-Q8 Flash attention operators in the existing fixture.
 * Sparse constructed weights give independent FP64 expanded-key/value dots;
 * softmax is independently evaluated on the declared half operands. This is
 * not model quality or a performance benchmark. The existing tolerance stays. */
#include "glm53_half_reference.h"
static size_t mha_outside,mha_projection_checks,mha_attention_checks;
static void mha_observe(double actual,double expected,int projection) {
    double delta=fabs(actual-expected);CHECK(isfinite(actual) && isfinite(expected));
    if(delta>peak)peak=delta;
    if(delta>8e-5+5e-5*fabs(expected)) {
        if(mha_outside<5)fprintf(stderr,"MHA %s actual %.17g expected %.17g delta %.9g\n",
            projection?"projection":"attention",actual,expected,delta);
        ++mha_outside;
    }
    if(projection)++mha_projection_checks;else ++mha_attention_checks;
}
static void mha_set_code(unsigned char *w,unsigned k,size_t row,unsigned col,int value_) {
    w[row*(k/32)*34+(col/32)*34+2+col%32]=(unsigned char)value_;
}
static double mha_key(const unsigned char *w,const uint16_t *latent,
    unsigned t,unsigned h,unsigned d) {
    double sum=0;
    const unsigned shift[]={0,29,101};
    for(unsigned z=0;z<3;++z) {
        unsigned j0=(197u*(d+512-7*h%256-shift[z]))%256;
        for(unsigned j=j0;j<512;j+=256) {
            const unsigned char *row=w+((size_t)h*512+j)*272;
            double weight=half_decode(half_encode((float)decode(row,8,d)));
            sum+=weight*half_decode(latent[(size_t)t*512+j]);
        }
    }
    return sum;
}
static double mha_value(const unsigned char *w,const uint16_t *latent,
    unsigned t,unsigned h,unsigned d) {
    const unsigned shift[]={0,137,311};double sum=0;
    const unsigned char *row=w+((size_t)h*256+d)*544;
    for(unsigned z=0;z<3;++z) {
        unsigned j=(17*d+11*h+shift[z])%512;
        double weight=half_decode(half_encode((float)decode(row,8,j)));
        sum+=weight*half_decode(latent[(size_t)t*512+j]);
    }
    return sum;
}
static void mha_invoke(lie_glm53_gpu_buffer *const b[GB_BUFFERS],
    const mmq_guard *state,const mmq_guard *constants,unsigned pos,unsigned n,unsigned cap) {
    CHECK(lie_glm53_gpu_dsa_mha_batch(gpu,b,state[0].body,state[1].body,state[2].body,
        NULL,constants[0].body,constants[1].body,constants[2].body,constants[3].body,
        constants[4].body,pos,n,cap,&error)==LIE_OK);
}
static void mha_case(unsigned pos,unsigned n,int split) {
    mmq_new_context();lie_glm53_mha_plan p;
    CHECK(lie_glm53_mha_plan_make(pos,n,&p,&error)==LIE_OK);
    const unsigned cap=4096,prefix=pos+n;
    fprintf(stderr,"Flash dense MHA: position%u tokens%u prefix%u\n",pos,n,prefix);
    size_t prior=mha_outside;
    const unsigned roles[]={GB_SCORES,GB_SELECTED,GB_ATTENDED,GB_KV_NORM,
        GB_INDEX_RAW,GB_INDEX_GATE,GB_INDEX_Q,GB_INDEX_WEIGHTS,GB_Q_LOW,
        GB_DSA_Q,GB_HEADS,GB_EXPERT};
    const size_t sizes[]={(size_t)n*(cap/4)*4,(size_t)n*2051*4,p.cache_bytes,
        (size_t)n*2048,(size_t)n*512,(size_t)n*512,(size_t)n*16384,(size_t)n*128,
        p.cache_bytes,p.query_bytes,p.query_bytes,p.workspace_bytes};
    mmq_guard buffers[12],state[3],constants[5];
    lie_glm53_gpu_buffer *b[GB_BUFFERS]={0};void *input[12]={0};
    for(unsigned i=0;i<12;++i) {
        if((i>=3 && i<=7) || i==9) {
            float *x=malloc(sizes[i]);CHECK(x);input[i]=x;
            for(size_t j=0;j<sizes[i]/4;++j)x[j]=value((unsigned)j+i*31)/16;
        }
        buffers[i]=mmq_buffer(sizes[i],input[i]);b[roles[i]]=buffers[i].body;
    }
    uint16_t *latent=malloc(cap*1024ull);float *tail=malloc(4096);
    unsigned char *pool=malloc(cap/4*256ull);CHECK(latent && tail && pool);
    for(size_t i=0;i<(size_t)cap*512;++i)latent[i]=half_encode(value((unsigned)i+79)/16);
    for(unsigned i=0;i<1024;++i)tail[i]=value(i+139)/8;
    memset(pool,0x34,cap/4*256ull);
    state[0]=mmq_buffer(cap*1024ull,latent);
    state[1]=mmq_buffer(cap/4*256ull,pool);state[2]=mmq_buffer(4096,tail);
    float norm[128],bias[128];uint16_t ape[512];
    for(unsigned i=0;i<128;++i){norm[i]=1+value(i)/32;bias[i]=value(i+19)/32;}
    memset(ape,0,sizeof(ape));
    constants[0]=mmq_buffer(sizeof(norm),norm);constants[1]=mmq_buffer(sizeof(bias),bias);
    constants[2]=mmq_buffer(sizeof(ape),ape);
    unsigned char *wk=calloc(1,p.weight_bytes),*wv=calloc(1,p.weight_bytes);CHECK(wk && wv);
    for(size_t i=0;i<p.weight_bytes;i+=34) {
        wk[i]=wv[i]=(i/34)%3==0?1:0;wk[i+1]=wv[i+1]=0x24;
    }
    for(unsigned h=0;h<64;++h) {
        for(unsigned j=0;j<512;++j) {
            unsigned d=(j*13+h*7)%256;size_t row=(size_t)h*512+j;
            mha_set_code(wk,256,row,d,2+(j+h)%5);
            mha_set_code(wk,256,row,(d+29)%256,-1-(int)((j+2*h)%3));
            mha_set_code(wk,256,row,(d+101)%256,1+(j+3*h)%2);
        }
        for(unsigned d=0;d<256;++d) {
            unsigned j=(d*17+h*11)%512;size_t row=(size_t)h*256+d;
            mha_set_code(wv,512,row,j,2+(d+h)%5);
            mha_set_code(wv,512,row,(j+137)%512,-1-(int)((d+2*h)%3));
            mha_set_code(wv,512,row,(j+311)%512,1+(d+3*h)%2);
        }
    }
    constants[3]=mmq_buffer(p.weight_bytes,wk);constants[4]=mmq_buffer(p.weight_bytes,wv);
    if(pos==7) {
        lie_glm53_gpu_buffer *short_w=NULL,*short_scratch=NULL,*unaligned_q=NULL;
        CHECK(lie_glm53_gpu_view(gpu,constants[4].body,0,p.weight_bytes-2,&short_w,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_view(gpu,b[GB_EXPERT],0,p.workspace_bytes-16,&short_scratch,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_view(gpu,buffers[9].root,MMQ_GUARD+1,p.query_bytes,&unaligned_q,&error)==LIE_OK);
        for(unsigned c=0;c<4;++c) {
            lie_glm53_gpu_buffer *bad[GB_BUFFERS];memcpy(bad,b,sizeof(bad));
            if(c==1)bad[GB_EXPERT]=short_scratch;
            if(c==2)bad[GB_DSA_Q]=unaligned_q;
            if(c==3)bad[GB_HEADS]=b[GB_DSA_Q];
            CHECK(lie_glm53_gpu_dsa_mha_batch(gpu,bad,state[0].body,state[1].body,state[2].body,
                NULL,constants[0].body,constants[1].body,constants[2].body,constants[3].body,
                c==0?short_w:constants[4].body,pos,n,cap,&error)==LIE_INVALID);
        }
        mmq_unchanged(state[0],latent);mmq_unchanged(state[1],pool);mmq_unchanged(state[2],tail);
        mmq_sentinel(buffers[2]);mmq_sentinel(buffers[8]);mmq_sentinel(buffers[10]);mmq_sentinel(buffers[11]);
    }
    CHECK(lie_glm53_gpu_scope_begin(gpu,&error)==LIE_OK);
    mha_invoke(b,state,constants,pos,n,cap);
    CHECK(lie_glm53_gpu_scope_end(gpu,&error)==LIE_OK);
    for(unsigned t=0;t<n;++t)for(unsigned j=0;j<512;++j)
        latent[(size_t)(pos+t)*512+j]=half_encode(((float *)input[3])[(size_t)t*512+j]);
    mmq_unchanged(state[0],latent);
    uint16_t *expanded[2]={(uint16_t *)mmq_read(buffers[8]),(uint16_t *)mmq_read(buffers[2])};
    size_t values=(size_t)prefix*16384;
    for(unsigned which=0;which<2;++which) {
        for(size_t i=0;i<values;++i)CHECK(isfinite(half_decode(expanded[which][i])));
        size_t samples=prefix<=80?values:8192;
        for(size_t i=0;i<samples;++i) {
            size_t at=prefix<=80?i:((i*UINT64_C(2654435761))%values);
            unsigned t=(unsigned)(at/16384),h=(unsigned)(at/256)%64,d=(unsigned)at%256;
            double expected=which?mha_value(wv,latent,t,h,d):mha_key(wk,latent,t,h,d);
            mha_observe(half_decode(expanded[which][at]),expected,1);
        }
    }
    float *actual=(float *)mmq_read(buffers[10]);
    for(size_t i=0;i<p.query_bytes/4;++i)CHECK(isfinite(actual[i]));
    double *scores=malloc(prefix*sizeof(double));CHECK(scores);
    const unsigned hs[]={0,1,17,31,63},ds[]={0,1,15,31,63,127,255};
    unsigned ts[]={0,n/2,n-1};
    for(unsigned ti=0;ti<3;++ti)for(unsigned hi=0;hi<5;++hi) {
        unsigned t=ts[ti],h=hs[hi],visible=pos+t+1;double maximum=-INFINITY,total=0;
        for(unsigned row=0;row<visible;++row) {
            double score=0;
            for(unsigned d=0;d<256;++d) {
                double q=half_decode(half_encode(((float *)input[9])[(size_t)t*16384+h*256+d]*0.0625f));
                double k=half_decode(half_encode((float)mha_key(wk,latent,row,h,d)));
                score+=q*k;
            }
            scores[row]=score;if(score>maximum)maximum=score;
        }
        for(unsigned row=0;row<visible;++row){scores[row]=exp(scores[row]-maximum);total+=scores[row];}
        for(unsigned di=0;di<7;++di) {
            unsigned d=ds[di];double expected=0;
            for(unsigned row=0;row<visible;++row) {
                double v=half_decode(half_encode((float)mha_value(wv,latent,row,h,d)));
                expected+=scores[row]/total*v;
            }
            mha_observe(actual[(size_t)t*16384+h*256+d],expected,0);
        }
    }
    if(split) {
        /* New dense dispatch must preserve the same persistent state and
         * outputs when a prefix is resumed at a query-tile boundary. */
        unsigned char *full_pool=mmq_read(state[1]),*full_tail=mmq_read(state[2]);
        CHECK(lie_glm53_gpu_write(gpu,state[1].body,pool,state[1].bytes,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_write(gpu,state[2].body,tail,4096,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_scope_begin(gpu,&error)==LIE_OK);
        mha_invoke(b,state,constants,0,32,cap);
        lie_glm53_gpu_buffer *part[GB_BUFFERS];memcpy(part,b,sizeof(part));
        const unsigned rr[]={GB_KV_NORM,GB_INDEX_RAW,GB_INDEX_GATE,GB_INDEX_Q,GB_INDEX_WEIGHTS,GB_DSA_Q,GB_HEADS};
        const unsigned width[]={2048,512,512,16384,128,65536,65536};
        for(unsigned i=0;i<7;++i)CHECK(lie_glm53_gpu_view(gpu,b[rr[i]],32ull*width[i],
            (size_t)(n-32)*width[i],&part[rr[i]],&error)==LIE_OK);
        mha_invoke(part,state,constants,32,n-32,cap);
        CHECK(lie_glm53_gpu_scope_end(gpu,&error)==LIE_OK);
        mmq_unchanged(buffers[10],actual);mmq_unchanged(state[0],latent);
        mmq_unchanged(state[1],full_pool);mmq_unchanged(state[2],full_tail);
        free(full_pool);free(full_tail);
    }
    if(n<=65) {
        /* Alter future latent rows, retaining the first query and its exact
         * visible prefix; the complete first output head row must not move. */
        float *changed=malloc(sizes[3]);CHECK(changed);memcpy(changed,input[3],sizes[3]);
        for(size_t i=512;i<sizes[3]/4;++i)changed[i]+=value((unsigned)i+109)/2;
        CHECK(lie_glm53_gpu_write(gpu,b[GB_KV_NORM],changed,sizes[3],&error)==LIE_OK);
        CHECK(lie_glm53_gpu_scope_begin(gpu,&error)==LIE_OK);
        mha_invoke(b,state,constants,pos,n,cap);
        CHECK(lie_glm53_gpu_scope_end(gpu,&error)==LIE_OK);
        float first[16384];CHECK(lie_glm53_gpu_read(gpu,b[GB_HEADS],first,sizeof(first),&error)==LIE_OK);
        CHECK(!memcmp(first,actual,sizeof(first)));free(changed);
        CHECK(lie_glm53_gpu_write(gpu,b[GB_KV_NORM],input[3],sizes[3],&error)==LIE_OK);
    }
    for(unsigned i=0;i<12;++i){mmq_guards(buffers[i]);if(input[i])mmq_unchanged(buffers[i],input[i]);free(input[i]);}
    mmq_unchanged(constants[0],norm);mmq_unchanged(constants[1],bias);mmq_unchanged(constants[2],ape);
    mmq_unchanged(constants[3],wk);mmq_unchanged(constants[4],wv);
    for(unsigned i=0;i<3;++i)mmq_guards(state[i]);
    printf("{\"dense_mha\":true,\"position\":%u,\"tokens\":%u,\"split_exact\":%s,"
        "\"new_FP64_outside\":%zu,\"original_weights\":false,\"model_forward\":false}\n",
        pos,n,split?"true":"null",mha_outside-prior);fflush(stdout);
    free(scores);free(actual);free(expanded[0]);free(expanded[1]);
    free(latent);free(tail);free(pool);free(wk);free(wv);
}
static void mha_comparisons(void) {
    mha_case(7,17,0);mha_case(0,65,1);mha_case(2031,17,0);mha_case(0,2048,0);
}
