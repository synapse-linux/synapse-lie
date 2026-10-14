/* SPDX-License-Identifier: MIT */
/* Synthetic numerical operator only: no CPU model forward or original weights. */
#define _POSIX_C_SOURCE 200809L
#include "gpu_internal.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define D 128u
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"Check failed at line %d: %s (%s)\n",__LINE__,#x,error.message); failed=1; goto cleanup; } } while (0)
static double sigmoid(double x) { return 1.0/(1.0+exp(-x)); }
static double sample(size_t i, unsigned salt) {
    unsigned x=(unsigned)i*1664525u+salt*1013904223u;
    x^=x>>16; x*=2246822519u; x^=x>>13;
    return ((double)(x%20001)-10000.0)/10000.0;
}
/* Independent double scalar recurrence with [head][value][key] indexing.
 * No implementation reduction helpers or production output are used. */
static void reference(float **b, double *conv, double *state, double *out, unsigned heads) {
    size_t p=(size_t)heads*D;
    for (unsigned h=0;h<heads;++h) {
        double q[D],k[D],v[D],decay[D],y[D],qs=0,ks=0;
        for (unsigned j=0;j<D;++j) {
            size_t c=(size_t)h*D+j;
            double projected[3]={0,0,0};
            for (unsigned kind=0;kind<3;++kind) {
                double *history=conv+kind*3*p;
                float *w=b[GLM_KDA_Q_CONV+kind]+4*c;
                for (unsigned t=0;t<3;++t) projected[kind]+=history[t*p+c]*w[t];
                projected[kind]+=b[GLM_KDA_Q+kind][c]*w[3];
                history[c]=history[p+c]; history[p+c]=history[2*p+c]; history[2*p+c]=b[GLM_KDA_Q+kind][c];
                projected[kind]*=sigmoid(projected[kind]);
            }
            q[j]=projected[0]; k[j]=projected[1]; v[j]=projected[2];
            qs+=q[j]*q[j]; ks+=k[j]*k[j];
            decay[j]=exp(-5*sigmoid(exp(b[GLM_KDA_A_LOG][h])*(b[GLM_KDA_GATE][c]+b[GLM_KDA_DT_BIAS][c])));
        }
        for (unsigned j=0;j<D;++j) { q[j]/=sqrt(qs+1e-6)*sqrt(D); k[j]/=sqrt(ks+1e-6); }
        double beta=sigmoid(b[GLM_KDA_BETA][h]),ys=0;
        for (unsigned value=0;value<D;++value) {
            double *row=state+((size_t)h*D+value)*D;
            double prediction=0;
            for (unsigned key=0;key<D;++key) { row[key]*=decay[key]; prediction+=row[key]*k[key]; }
            double delta=(v[value]-prediction)*beta;
            y[value]=0;
            for (unsigned key=0;key<D;++key) { row[key]+=k[key]*delta; y[value]+=row[key]*q[key]; }
            ys+=y[value]*y[value];
        }
        for (unsigned value=0;value<D;++value)
            out[(size_t)h*D+value]=y[value]/sqrt(ys/D+1e-5)*b[GLM_KDA_OUT_NORM][value]*sigmoid(b[GLM_KDA_OUT_GATE][(size_t)h*D+value]);
    }
}
static int compare(const char *name, const float *actual, const double *expected, size_t n, double *peak) {
    for (size_t i=0;i<n;++i) {
        double delta=fabs(actual[i]-expected[i]);
        if (delta>*peak) *peak=delta;
        if (!isfinite(actual[i]) || delta>3e-5+3e-5*fabs(expected[i])) {
            fprintf(stderr,"%s[%zu]: actual %.9g expected %.17g delta %.9g\n",name,i,actual[i],expected[i],delta); return 0;
        }
    }
    return 1;
}
static int run(unsigned heads, int warm) {
    lie_error error={{0}}; lie_glm53_gpu *gpu=NULL;
    lie_glm53_gpu_buffer *device[GLM_KDA_BUFFERS]={0};
    float *host[GLM_KDA_BUFFERS]={0}; double *conv=NULL,*state=NULL,*out=NULL;
    int failed=0; size_t p=(size_t)heads*D;
    size_t count[GLM_KDA_BUFFERS]={p,9*p,128*p,p,p,p,p,heads,p,4*p,4*p,4*p,heads,p,128};
    for (unsigned i=0;i<GLM_KDA_BUFFERS;++i) { host[i]=calloc(count[i],sizeof(float)); CHECK(host[i]); }
    conv=calloc(9*p,sizeof(double)); state=calloc(128*p,sizeof(double)); out=calloc(p,sizeof(double));
    CHECK(conv && state && out);
    for (size_t i=0;i<9*p;++i) conv[i]=host[GLM_KDA_CONV][i]=warm?(float)(sample(i,91)*0.3):0;
    for (size_t i=0;i<128*p;++i) state[i]=host[GLM_KDA_STATE][i]=warm?(float)(sample(i,93)*0.05):0;
    for (unsigned kind=0;kind<3;++kind) for (size_t i=0;i<4*p;++i)
        host[GLM_KDA_Q_CONV+kind][i]=(float)(0.1+sample(i,kind+31)*0.4);
    for (size_t i=0;i<p;++i) host[GLM_KDA_DT_BIAS][i]=(float)(sample(i,41)*0.4);
    for (unsigned h=0;h<heads;++h) host[GLM_KDA_A_LOG][h]=(float)(sample(h,53)*1.5);
    for (unsigned j=0;j<D;++j) host[GLM_KDA_OUT_NORM][j]=(float)(1+sample(j,61)*0.5);
    CHECK(lie_glm53_gpu_open(&gpu,&error)==LIE_OK);
    for (unsigned i=0;i<GLM_KDA_BUFFERS;++i) {
        CHECK(lie_glm53_gpu_alloc(gpu,count[i]*sizeof(float),&device[i],&error)==LIE_OK);
        CHECK(lie_glm53_gpu_write(gpu,device[i],host[i],count[i]*sizeof(float),&error)==LIE_OK);
    }
    CHECK(lie_glm53_gpu_kda(gpu,device,0,&error)==LIE_INVALID);
    CHECK(lie_glm53_gpu_kda(gpu,device,65,&error)==LIE_INVALID);
    lie_glm53_gpu_buffer *saved=device[GLM_KDA_K]; device[GLM_KDA_K]=device[GLM_KDA_Q];
    CHECK(lie_glm53_gpu_kda(gpu,device,heads,&error)==LIE_INVALID);
    device[GLM_KDA_K]=saved;
    double peak_out=0,peak_state=0,peak_conv=0;
    for (unsigned token=0;token<17;++token) {
        for (unsigned kind=GLM_KDA_Q;kind<=GLM_KDA_OUT_GATE;++kind) {
            for (size_t i=0;i<count[kind];++i) host[kind][i]=(float)(sample(i,kind*43+token)*1.7);
            CHECK(lie_glm53_gpu_write(gpu,device[kind],host[kind],count[kind]*sizeof(float),&error)==LIE_OK);
        }
        reference(host,conv,state,out,heads);
        CHECK(lie_glm53_gpu_kda(gpu,device,heads,&error)==LIE_OK);
        for (unsigned kind=0;kind<3;++kind)
            CHECK(lie_glm53_gpu_read(gpu,device[kind],host[kind],count[kind]*sizeof(float),&error)==LIE_OK);
        CHECK(compare("output",host[GLM_KDA_OUT],out,p,&peak_out));
        CHECK(compare("convolution",host[GLM_KDA_CONV],conv,9*p,&peak_conv));
        CHECK(compare("recurrent",host[GLM_KDA_STATE],state,128*p,&peak_state));
    }
    printf("{\"heads\":%u,\"warm_state\":%s,\"steps\":17,\"output_max_abs\":%.17g,\"state_max_abs\":%.17g,\"conv_max_abs\":%.17g,\"pass\":true}\n",heads,warm?"true":"false",peak_out,peak_state,peak_conv);
cleanup:
    if (lie_glm53_gpu_close(&gpu,&error)!=LIE_OK) { fprintf(stderr,"GPU close: %s\n",error.message); failed=1; }
    for (unsigned i=0;i<GLM_KDA_BUFFERS;++i) free(host[i]);
    free(conv); free(state); free(out); return failed;
}
#include "glm53_kda_prefill_gpu.inc"
#include "glm53_kda_chunk_gpu.inc"
int main(int argc, char **argv) {
    if (argc==2 && !strcmp(argv[1],"--chunk-only"))
        return chunk_only();
    if (argc==2 && !strcmp(argv[1],"--prefill-only"))
        return prefill_only();
    if (argc==2 && !strcmp(argv[1],"--prefill-history-only"))
        return prefill_case(64,3,1,1);
    if (argc==2 && !strcmp(argv[1],"--prefill-full-only"))
        return prefill_case(64,2048,1025,1);
    if (argc!=1) {
        fprintf(stderr,"Usage: test_glm53_kda_gpu [--prefill-only|--prefill-history-only|--prefill-full-only|--chunk-only]\n");
        return 2;
    }
    if (run(1,0) || run(2,1) || run(64,1)) return 1;
    puts("GLM KDA GPU synthetic operator passes; no model forward or performance claim");
    return 0;
}
