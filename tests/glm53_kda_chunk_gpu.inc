/* SPDX-License-Identifier: MIT */
/* Complete new Kyojin-derived operator, not a model benchmark. Numerical
 * disagreements retain exit 1 but do not suppress the paired component time.
 * Full real geometry exceeds MALL. A small case uses the independent FP64
 * recurrence; the real shape compares all outputs and persistent state to
 * the retained F32 GPU operator, then checks a chunk-aligned continuation. */
#include "kda_chunk_internal.h"
#include <time.h>
static int chunk_compare(const char *name,const float *a,const float *b,
    const double *d,size_t n,unsigned heads,unsigned tokens) {
    size_t violations=0,nonfinite=0;double peak=0,squares=0,expected_squares=0;
    for(size_t i=0;i<n;++i) {
        double expected=d?d[i]:b[i],delta=fabs((double)a[i]-expected);
        if(!isfinite(a[i]) || !isfinite(expected)) {++nonfinite;++violations;continue;}
        if(delta>peak)peak=delta;
        squares+=delta*delta;expected_squares+=expected*expected;
        if(delta>3e-5+3e-5*fabs(expected))++violations;
    }
    printf("{\"kind\":\"KDA chunk numerical\",\"comparison\":\"%s\","
        "\"heads\":%u,\"tokens\":%u,\"elements\":%zu,\"violations\":%zu,"
        "\"nonfinite\":%zu,\"max_abs\":%.17g,\"rms\":%.17g,"
        "\"relative_l2\":%.17g,\"absolute_tolerance\":0.00003,"
        "\"relative_tolerance\":0.00003}\n",name,heads,tokens,n,violations,
        nonfinite,peak,sqrt(squares/n),sqrt(squares/(expected_squares+1e-300)));
    return violations!=0;
}
static int chunk_case(unsigned heads,unsigned tokens,unsigned split) {
    enum {GUARD=64}; /* 256-byte workspace and vector alignment */
    lie_error error={{0}};int failed=0,numeric_failed=0;
    lie_glm53_gpu *gpu=NULL;
    lie_glm53_gpu_buffer *root[2][GLM_KDA_BUFFERS]={{0}},*b[2][GLM_KDA_BUFFERS]={{0}};
    lie_glm53_gpu_buffer *work_root=NULL,*work=NULL,*invalid=NULL;
    float *host[GLM_KDA_BUFFERS]={0},*actual=NULL,*control=NULL,*full[3]={0};
    double *conv=NULL,*state=NULL,*oracle=NULL;
    const size_t p=(size_t)heads*D,a=p*tokens;
    const size_t count[GLM_KDA_BUFFERS]={a,9*p,128*p,a,a,a,a,(size_t)heads*tokens,
        a,4*p,4*p,4*p,heads,p,D};
    size_t largest=128*p;lie_glm53_kda_chunk_plan plan;
    CHECK(lie_glm53_kda_chunk_make(heads,tokens,&plan,&error)==LIE_OK);
    for(unsigned i=0;i<GLM_KDA_BUFFERS;++i) {
        if(count[i]>largest)largest=count[i];
        host[i]=malloc((count[i]+2*GUARD)*4);CHECK(host[i]);
        memset(host[i],0xa5,(count[i]+2*GUARD)*4);
        for(size_t j=0;j<count[i];++j)host[i][GUARD+j]=0;
    }
    actual=malloc((largest+2*GUARD)*4);control=malloc((largest+2*GUARD)*4);
    CHECK(actual && control);
    for(unsigned i=0;i<3;++i){full[i]=malloc(count[i]*4);CHECK(full[i]);}
    for(size_t i=0;i<9*p;++i)host[GLM_KDA_CONV][GUARD+i]=(float)(sample(i,91)*0.3);
    for(size_t i=0;i<128*p;++i)host[GLM_KDA_STATE][GUARD+i]=(float)(sample(i,93)*0.05);
    for(unsigned kind=0;kind<3;++kind)for(size_t i=0;i<4*p;++i)
        host[GLM_KDA_Q_CONV+kind][GUARD+i]=(float)(0.1+sample(i,kind+31)*0.4);
    for(size_t i=0;i<p;++i)host[GLM_KDA_DT_BIAS][GUARD+i]=(float)(sample(i,41)*0.4);
    for(unsigned h=0;h<heads;++h)host[GLM_KDA_A_LOG][GUARD+h]=(float)(sample(h,53)*1.5);
    for(unsigned j=0;j<D;++j)host[GLM_KDA_OUT_NORM][GUARD+j]=(float)(1+sample(j,61)*0.5);
    for(unsigned token=0;token<tokens;++token)
        for(unsigned kind=GLM_KDA_Q;kind<=GLM_KDA_OUT_GATE;++kind) {
            size_t width=kind==GLM_KDA_BETA?heads:p;
            for(size_t i=0;i<width;++i)host[kind][GUARD+(size_t)token*width+i]=
                (float)(sample(i,kind*43+token)*1.7);
        }
    if(heads==1) {
        conv=malloc(9*p*sizeof(double));state=malloc(128*p*sizeof(double));
        oracle=malloc(a*sizeof(double));CHECK(conv && state && oracle);
        for(size_t i=0;i<9*p;++i)conv[i]=host[GLM_KDA_CONV][GUARD+i];
        for(size_t i=0;i<128*p;++i)state[i]=host[GLM_KDA_STATE][GUARD+i];
        for(unsigned t=0;t<tokens;++t) {
            float *row[GLM_KDA_BUFFERS];
            for(unsigned i=0;i<GLM_KDA_BUFFERS;++i)row[i]=host[i]+GUARD;
            for(unsigned i=GLM_KDA_Q;i<=GLM_KDA_OUT_GATE;++i)
                row[i]+=(size_t)t*(i==GLM_KDA_BETA?heads:p);
            reference(row,conv,state,oracle+(size_t)t*p,heads);
        }
    }
    CHECK(lie_glm53_gpu_open(&gpu,&error)==LIE_OK);
    for(unsigned i=0;i<GLM_KDA_BUFFERS;++i)for(unsigned v=0;v<2;++v) {
        CHECK(lie_glm53_gpu_alloc(gpu,(count[i]+2*GUARD)*4,&root[v][i],&error)==LIE_OK);
        CHECK(lie_glm53_gpu_write(gpu,root[v][i],host[i],(count[i]+2*GUARD)*4,&error)==LIE_OK);
        CHECK(lie_glm53_gpu_view(gpu,root[v][i],GUARD*4,count[i]*4,&b[v][i],&error)==LIE_OK);
    }
    CHECK(lie_glm53_gpu_alloc(gpu,plan.workspace_bytes+2*GUARD*4,&work_root,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_view(gpu,work_root,GUARD*4,plan.workspace_bytes,&work,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_kda_chunk(gpu,NULL,work,heads,tokens,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_kda_chunk(gpu,b[1],work,0,tokens,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_kda_chunk(gpu,b[1],work,65,tokens,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_kda_chunk(gpu,b[1],work,heads,0,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_kda_chunk(gpu,b[1],work,heads,2049,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_view(gpu,work_root,GUARD*4,plan.workspace_bytes-1,&invalid,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_kda_chunk(gpu,b[1],invalid,heads,tokens,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_view(gpu,work_root,GUARD*4+4,plan.workspace_bytes,&invalid,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_kda_chunk(gpu,b[1],invalid,heads,tokens,&error)==LIE_INVALID);
    lie_glm53_gpu_buffer *saved=b[1][GLM_KDA_K];b[1][GLM_KDA_K]=b[1][GLM_KDA_Q];
    CHECK(lie_glm53_gpu_kda_chunk(gpu,b[1],work,heads,tokens,&error)==LIE_INVALID);
    b[1][GLM_KDA_K]=saved;
    for(unsigned i=0;i<GLM_KDA_BUFFERS;++i) {
        CHECK(lie_glm53_gpu_read(gpu,root[1][i],actual,(count[i]+2*GUARD)*4,&error)==LIE_OK);
        CHECK(!memcmp(actual,host[i],(count[i]+2*GUARD)*4));
    }
    double seconds[2];
    for(unsigned v=0;v<2;++v) {
        struct timespec begin,end;
        CHECK(clock_gettime(CLOCK_MONOTONIC,&begin)==0);
        CHECK(lie_glm53_gpu_scope_begin(gpu,&error)==LIE_OK);
        CHECK((v?lie_glm53_gpu_kda_chunk(gpu,b[v],work,heads,tokens,&error):
            lie_glm53_gpu_kda_prefill(gpu,b[v],NULL,NULL,heads,tokens,&error))==LIE_OK);
        CHECK(lie_glm53_gpu_scope_end(gpu,&error)==LIE_OK);
        CHECK(clock_gettime(CLOCK_MONOTONIC,&end)==0);
        seconds[v]=(end.tv_sec-begin.tv_sec)+(end.tv_nsec-begin.tv_nsec)*1e-9;
    }
    printf("{\"kind\":\"KDA chunk complete operator timing\",\"heads\":%u,\"tokens\":%u,"
        "\"reference_seconds\":%.9f,\"candidate_seconds\":%.9f,\"workspace_bytes\":%zu,"
        "\"timing_pairs\":1,\"includes_preparation_and_state\":true,\"model_benchmark\":false}\n",
        heads,tokens,seconds[0],seconds[1],plan.workspace_bytes);
    const char *names[]={"output GPU F32","convolution GPU F32","recurrent GPU F32"};
    const char *fp64_names[]={"output FP64","convolution FP64","recurrent FP64"};
    for(unsigned i=0;i<GLM_KDA_BUFFERS;++i) {
        CHECK(lie_glm53_gpu_read(gpu,root[1][i],actual,(count[i]+2*GUARD)*4,&error)==LIE_OK);
        CHECK(!memcmp(actual,host[i],GUARD*4));
        CHECK(!memcmp(actual+GUARD+count[i],host[i]+GUARD+count[i],GUARD*4));
        if(i>=3)CHECK(!memcmp(actual+GUARD,host[i]+GUARD,count[i]*4));
        if(i<3) {
            memcpy(full[i],actual+GUARD,count[i]*4);
            CHECK(lie_glm53_gpu_read(gpu,b[0][i],control,count[i]*4,&error)==LIE_OK);
            numeric_failed|=chunk_compare(names[i],full[i],control,NULL,count[i],heads,tokens);
            if(i==GLM_KDA_CONV)CHECK(!memcmp(full[i],control,count[i]*4));
            if(oracle) {
                const double *ref=i==0?oracle:i==1?conv:state;
                numeric_failed|=chunk_compare(fp64_names[i],full[i],NULL,ref,count[i],heads,tokens);
                CHECK(!chunk_compare("control FP64",control,NULL,ref,count[i],heads,tokens));
            }
        }
    }
    /* Restart from the same nonzero state, then cross a 64-token boundary. */
    if(split) {
        for(unsigned i=0;i<3;++i)
            CHECK(lie_glm53_gpu_write(gpu,b[1][i],host[i]+GUARD,count[i]*4,&error)==LIE_OK);
        for(unsigned part=0;part<2;++part) {
            unsigned start=part?split:0,n=part?tokens-split:split;
            lie_glm53_gpu_buffer *piece[GLM_KDA_BUFFERS];
            for(unsigned i=0;i<GLM_KDA_BUFFERS;++i) {
                piece[i]=b[1][i];
                if(i==0 || (i>=GLM_KDA_Q && i<=GLM_KDA_OUT_GATE)) {
                    size_t width=i==GLM_KDA_BETA?heads:p;
                    CHECK(lie_glm53_gpu_view(gpu,root[1][i],(GUARD+(size_t)start*width)*4,
                        (size_t)n*width*4,&piece[i],&error)==LIE_OK);
                }
            }
            CHECK(lie_glm53_gpu_kda_chunk(gpu,piece,work,heads,n,&error)==LIE_OK);
        }
        for(unsigned i=0;i<3;++i) {
            CHECK(lie_glm53_gpu_read(gpu,b[1][i],actual,count[i]*4,&error)==LIE_OK);
            CHECK(!memcmp(full[i],actual,count[i]*4));
        }
    }
    CHECK(lie_glm53_gpu_read(gpu,work_root,actual,GUARD*4,&error)==LIE_OK);
    for(unsigned i=0;i<GUARD;++i)CHECK(actual[i]==0);
    CHECK(lie_glm53_gpu_view(gpu,work_root,GUARD*4+plan.workspace_bytes,GUARD*4,&invalid,&error)==LIE_OK);
    CHECK(lie_glm53_gpu_read(gpu,invalid,actual,GUARD*4,&error)==LIE_OK);
    for(unsigned i=0;i<GUARD;++i)CHECK(actual[i]==0);
    printf("{\"kind\":\"KDA chunk state contract\",\"heads\":%u,\"tokens\":%u,"
        "\"split\":%u,\"split_full_bytes\":true,\"guards_and_inputs_unchanged\":true,"
        "\"numerical_pass\":%s,\"original_weights\":false}\n",heads,tokens,split,
        numeric_failed?"false":"true");
cleanup:
    if(lie_glm53_gpu_close(&gpu,&error)!=LIE_OK){fprintf(stderr,"GPU close: %s\n",error.message);failed=1;}
    for(unsigned i=0;i<GLM_KDA_BUFFERS;++i)free(host[i]);
    for(unsigned i=0;i<3;++i)free(full[i]);
    free(actual);free(control);free(conv);free(state);free(oracle);
    return failed || numeric_failed;
}
static int chunk_only(void) {
    int result=chunk_case(1,65,64);
    result|=chunk_case(64,2048,1024);
    return result;
}
