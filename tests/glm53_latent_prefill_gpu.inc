/* SPDX-License-Identifier: MIT */
/* Existing GPU fixture: Flash selected-latent prefill, no original model.
 * FP64 independently evaluates the declared half-query dot/softmax; original
 * F32-query FP64 drift is reported separately, not hidden as quality parity. */
#include <time.h>
static size_t latent_outside,latent_fp64_checks;
static double latent_query_rounding_peak,latent_control_peak;
static double latent_seconds(void) {
    struct timespec t;CHECK(clock_gettime(CLOCK_MONOTONIC,&t)==0);
    return t.tv_sec+t.tv_nsec*1e-9;
}
static void latent_observe(double actual,double expected) {
    double delta=fabs(actual-expected);CHECK(isfinite(actual) && isfinite(expected));
    if(delta>peak)peak=delta;
    if(delta>8e-5+5e-5*fabs(expected)) {
        if(latent_outside<5)fprintf(stderr,"Sparse prefill actual %.17g expected %.17g delta %.9g\n",actual,expected,delta);
        ++latent_outside;
    }
    ++latent_fp64_checks;
}
static void latent_samples(unsigned pos,unsigned n,const float *q,const uint16_t *cache,
    const int32_t *ids,const float *out) {
    const unsigned ts[]={0,5,n/2,n-1},hs[]={0,1,17,31,63},ds[]={0,1,31,127,255,511};
    double scores[2][2051];
    for(unsigned ti=0;ti<4;++ti)for(unsigned hi=0;hi<5;++hi) {
        unsigned t=ts[ti],h=hs[hi],visible=pos+t+1,count=visible<=2048?visible:2051;
        double maximum[2]={-INFINITY,-INFINITY},total[2]={0,0};
        for(unsigned slot=0;slot<count;++slot) {
            int32_t id=ids[(size_t)t*2051+slot];
            double sums[2]={0,0};
            if(id>=0 && (unsigned)id<visible) {
                for(unsigned d=0;d<512;++d) {
                    float scaled=q[((size_t)t*64+h)*512+d]*0.0625f;
                    double key=half_decode(cache[(size_t)id*512+d]);
                    sums[0]+=half_decode(half_encode(scaled))*key;
                    sums[1]+=(double)scaled*key;
                }
            } else sums[0]=sums[1]=-INFINITY;
            for(unsigned which=0;which<2;++which) {
                scores[which][slot]=sums[which];
                maximum[which]=fmax(maximum[which],sums[which]);
            }
        }
        for(unsigned which=0;which<2;++which)for(unsigned slot=0;slot<count;++slot) {
            double score=scores[which][slot];
            scores[which][slot]=isfinite(maximum[which]) && isfinite(score)?exp(score-maximum[which]):0;
            total[which]+=scores[which][slot];
        }
        for(unsigned di=0;di<6;++di) {
            unsigned d=ds[di];double expected[2]={0,0};
            for(unsigned slot=0;slot<count;++slot) {
                int32_t id=ids[(size_t)t*2051+slot];
                if(id>=0 && (unsigned)id<visible) {
                    double v=half_decode(cache[(size_t)id*512+d]);
                    for(unsigned which=0;which<2;++which)
                        if(total[which]>0)expected[which]+=scores[which][slot]/total[which]*v;
                }
            }
            latent_observe(out[((size_t)t*64+h)*512+d],expected[0]);
            double delta=fabs(expected[0]-expected[1]);
            if(delta>latent_query_rounding_peak)latent_query_rounding_peak=delta;
        }
    }
}
static unsigned latent_gcd(unsigned a,unsigned b) {
    while(b){unsigned c=a%b;a=b;b=c;}return a;
}
static void latent_ids(int32_t *ids,unsigned pos,unsigned n) {
    for(unsigned t=0;t<n;++t) {
        unsigned visible=pos+t+1,groups=visible/4;
        int32_t *row=ids+(size_t)t*2051;
        for(unsigned i=0;i<2051;++i)row[i]=INT32_MAX;
        if(visible<=2048)for(unsigned i=0;i<visible;++i)row[i]=(int32_t)i;
        else {
            unsigned step=37;while(latent_gcd(step,groups)!=1)++step;
            for(unsigned i=0;i<512;++i)for(unsigned j=0;j<4;++j)
                row[i*4+j]=(int32_t)(((i*step+t*13)%groups)*4+j);
            for(unsigned i=0;i<3;++i)row[2048+i]=i<visible%4?(int32_t)(visible-visible%4+i):-1;
        }
        /* Mixed invalid slots and an entirely empty selected row. */
        if(t==5)for(unsigned i=0;i<2051;++i)row[i]=-1;
        if(t==7){row[1]=-1;row[3]=INT32_MIN;row[9]=(int32_t)visible;row[17]=INT32_MAX;}
    }
}
static void latent_coupled(unsigned pos,unsigned n,unsigned cap,mmq_guard q,
    mmq_guard cache,mmq_guard ids,mmq_guard work,mmq_guard out,const float *queries,
    uint16_t *cache_host) {
    lie_glm53_gpu_buffer *b[GB_BUFFERS]={0};
    b[GB_Q_LOW]=q.body;b[GB_SELECTED]=ids.body;b[GB_EXPERT]=work.body;b[GB_ATTENDED]=out.body;
    const unsigned roles[]={GB_SCORES,GB_KV_NORM,GB_INDEX_RAW,GB_INDEX_GATE,GB_INDEX_Q,GB_INDEX_WEIGHTS};
    const size_t sizes[]={(size_t)n*(cap/4)*4,(size_t)n*2048,(size_t)n*512,
        (size_t)n*512,(size_t)n*16384,(size_t)n*128};
    mmq_guard extra[6];float *input[6]={0};
    for(unsigned i=0;i<6;++i) {
        if(i) {
            input[i]=malloc(sizes[i]);CHECK(input[i]);
            for(size_t j=0;j<sizes[i]/4;++j)input[i][j]=value((unsigned)j+i*13)/32;
        }
        extra[i]=mmq_buffer(sizes[i],input[i]);b[roles[i]]=extra[i].body;
    }
    float norm[128],bias[128],tail_host[1024];uint16_t ape[512];
    for(unsigned i=0;i<128;++i){norm[i]=1+value(i)/32;bias[i]=value(i+7)/32;}
    for(unsigned i=0;i<1024;++i)tail_host[i]=value(i+11)/32;
    for(unsigned i=0;i<512;++i)ape[i]=0;
    size_t pool_bytes=(size_t)(cap/4)*256;
    unsigned char *pool_host=malloc(pool_bytes);CHECK(pool_host);memset(pool_host,0x34,pool_bytes);
    mmq_guard pool=mmq_buffer(pool_bytes,pool_host),tail=mmq_buffer(sizeof(tail_host),tail_host);
    mmq_guard w[3]={mmq_buffer(sizeof(norm),norm),mmq_buffer(sizeof(bias),bias),mmq_buffer(sizeof(ape),ape)};
    CHECK(lie_glm53_gpu_scope_begin(gpu,&error)==LIE_OK);
    double start=latent_seconds();
    CHECK(lie_glm53_gpu_dsa_sparse_batch(gpu,b,cache.body,pool.body,tail.body,
        NULL,w[0].body,w[1].body,w[2].body,pos,n,cap,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_scope_end(gpu,&error)==LIE_OK);
    double candidate=latent_seconds()-start;
    float *actual=(float *)mmq_read(out);
    int32_t *selected=(int32_t *)mmq_read(ids);
    unsigned char *new_pool=mmq_read(pool),*new_tail=mmq_read(tail);
    for(unsigned t=0;t<n;++t)for(unsigned d=0;d<512;++d)
        cache_host[(size_t)(pos+t)*512+d]=half_encode(input[1][(size_t)t*512+d]);
    mmq_unchanged(cache,cache_host);
    latent_samples(pos,n,queries,cache_host,selected,actual);
    CHECK(lie_glm53_gpu_write(gpu,pool.body,pool_host,pool_bytes,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_write(gpu,tail.body,tail_host,sizeof(tail_host),&error)==LIE_OK);
    CHECK(lie_glm53_gpu_scope_begin(gpu,&error)==LIE_OK);
    start=latent_seconds();
    CHECK(lie_glm53_gpu_dsa_batch(gpu,b,cache.body,pool.body,tail.body,
        NULL,w[0].body,w[1].body,w[2].body,pos,n,cap,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_scope_end(gpu,&error)==LIE_OK);
    double control=latent_seconds()-start;
    float *original=(float *)mmq_read(out);size_t outside=0;
    for(size_t i=0;i<out.bytes/4;++i) {
        CHECK(isfinite(actual[i]) && isfinite(original[i]));
        double delta=fabs((double)actual[i]-original[i]);
        if(delta>latent_control_peak)latent_control_peak=delta;
        if(delta>8e-5+5e-5*fabs(original[i]))++outside;
    }
    mmq_unchanged(ids,selected);mmq_unchanged(cache,cache_host);
    mmq_unchanged(pool,new_pool);mmq_unchanged(tail,new_tail);
    mmq_unchanged(w[0],norm);mmq_unchanged(w[1],bias);mmq_unchanged(w[2],ape);
    for(unsigned i=0;i<6;++i){mmq_guards(extra[i]);if(i)mmq_unchanged(extra[i],input[i]);free(input[i]);}
    printf("{\"coupled_sparse_prefill\":true,\"tokens\":%u,\"position\":%u,"
        "\"state_selection_exact\":true,\"candidate_stage_s\":%.9g,\"retained_pair_stage_s\":%.9g,"
        "\"control_max_abs\":%.17g,\"control_outside\":%zu,\"canonical_performance\":false}\n",
        n,pos,candidate,control,latent_control_peak,outside);fflush(stdout);
    free(actual);free(original);free(selected);free(new_pool);free(new_tail);free(pool_host);
}
static void latent_case(unsigned pos,unsigned n,unsigned cap,int split,int coupled) {
    mmq_new_context();lie_glm53_latent_prefill_plan p;
    CHECK(lie_glm53_latent_prefill_plan_make(pos,n,cap,&p,&error)==LIE_OK);
    fprintf(stderr,"Flash sparse prefill position%u tokens%u capacity%u\n",pos,n,cap);
    float *q=malloc(p.query_bytes);uint16_t *cache=malloc(p.latent_bytes);
    int32_t *ids=malloc(p.selected_bytes);CHECK(q && cache && ids);
    for(size_t i=0;i<p.query_bytes/4;++i)q[i]=value((unsigned)i+29)/8;
    for(size_t i=0;i<p.latent_bytes/2;++i)cache[i]=half_encode(value((unsigned)i+71)/16);
    latent_ids(ids,pos,n);
    if(pos==2032)for(unsigned t=0;t<n;++t) {
        q[((size_t)t*64+31)*512]=INFINITY;q[((size_t)t*64+63)*512]=NAN;
    }
    mmq_guard dq=mmq_buffer(p.query_bytes,q),dc=mmq_buffer(p.latent_bytes,cache);
    mmq_guard di=mmq_buffer(p.selected_bytes,ids),dw=mmq_buffer(p.workspace_bytes,NULL),out=mmq_buffer(p.query_bytes,NULL);
    if(pos==2032) {
        lie_glm53_gpu_buffer *short_work=NULL,*unaligned_cache=NULL;
        CHECK(lie_glm53_gpu_view(gpu,dw.body,0,p.workspace_bytes-4,&short_work,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_view(gpu,dc.root,MMQ_GUARD+2,p.latent_bytes,&unaligned_cache,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_latent_prefill(gpu,out.body,dq.body,dc.body,di.body,short_work,pos,n,cap,&error)==LIE_INVALID);
        CHECK(lie_glm53_gpu_latent_prefill(gpu,out.body,dq.body,unaligned_cache,di.body,dw.body,pos,n,cap,&error)==LIE_INVALID);
        CHECK(lie_glm53_gpu_latent_prefill(gpu,dq.body,dq.body,dc.body,di.body,dw.body,pos,n,cap,&error)==LIE_INVALID);
        CHECK(lie_glm53_gpu_latent_prefill(gpu,out.body,dq.body,dc.body,di.body,dw.body,pos,1,cap,&error)==LIE_INVALID);
        mmq_sentinel(out);mmq_sentinel(dw);
    }
    CHECK(lie_glm53_gpu_scope_begin(gpu,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_latent_prefill(gpu,out.body,dq.body,dc.body,di.body,dw.body,pos,n,cap,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_scope_end(gpu,&error)==LIE_OK);
    float *actual=(float *)mmq_read(out);
    for(size_t i=0;i<p.query_bytes/4;++i)CHECK(isfinite(actual[i]));
    for(unsigned i=0;i<64*512;++i)CHECK(actual[5ull*64*512+i]==0);
    size_t before=latent_outside;
    latent_samples(pos,n,q,cache,ids,actual);
    if(split) {
        const unsigned starts[]={0,32},counts[]={32,n-32};
        CHECK(lie_glm53_gpu_scope_begin(gpu,&error)==LIE_OK);
        for(unsigned c=0;c<2;++c) {
            lie_glm53_gpu_buffer *qq=NULL,*ii=NULL,*oo=NULL;
            CHECK(lie_glm53_gpu_view(gpu,dq.body,(size_t)starts[c]*131072,(size_t)counts[c]*131072,&qq,&error)==LIE_OK);
            CHECK(lie_glm53_gpu_view(gpu,di.body,(size_t)starts[c]*2051*4,(size_t)counts[c]*2051*4,&ii,&error)==LIE_OK);
            CHECK(lie_glm53_gpu_view(gpu,out.body,(size_t)starts[c]*131072,(size_t)counts[c]*131072,&oo,&error)==LIE_OK);
            CHECK(lie_glm53_gpu_latent_prefill(gpu,oo,qq,dc.body,ii,dw.body,pos+starts[c],counts[c],cap,&error)==LIE_OK);
        }
        CHECK(lie_glm53_gpu_scope_end(gpu,&error)==LIE_OK);mmq_unchanged(out,actual);
    }
    if(n<=65) {
        lie_glm53_gpu_buffer *future=NULL;size_t bytes=(size_t)(cap-pos-1)*1024;
        uint16_t *changed=malloc(bytes);CHECK(changed);
        for(size_t i=0;i<bytes/2;++i)changed[i]=half_encode(value((unsigned)i+317)/2);
        CHECK(lie_glm53_gpu_view(gpu,dc.body,(size_t)(pos+1)*1024,bytes,&future,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_write(gpu,future,changed,bytes,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_latent_prefill(gpu,out.body,dq.body,dc.body,di.body,dw.body,pos,n,cap,&error)==LIE_OK);
        float first[64*512];CHECK(lie_glm53_gpu_read(gpu,out.body,first,sizeof(first),&error)==LIE_OK);
        CHECK(!memcmp(first,actual,sizeof(first)));
        CHECK(lie_glm53_gpu_write(gpu,dc.body,cache,p.latent_bytes,&error)==LIE_OK);free(changed);
    }
    mmq_unchanged(dq,q);mmq_unchanged(dc,cache);mmq_unchanged(di,ids);
    mmq_guards(dw);mmq_guards(out);
    printf("{\"sparse_prefill\":true,\"tokens\":%u,\"position\":%u,\"FP64_outside\":%zu,"
        "\"split_exact\":%s,\"original_model\":false}\n",n,pos,latent_outside-before,split?"true":"null");fflush(stdout);
    if(coupled)latent_coupled(pos,n,cap,dq,dc,di,dw,out,q,cache);
    free(q);free(cache);free(ids);free(actual);
}
static void latent_comparisons(void) {
    latent_case(2032,17,4096,0,0);
    latent_case(16384,65,32768,1,0);
    latent_case(131055,17,131072,0,0);
    latent_case(16384,2048,32768,0,1);
}
