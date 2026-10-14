/* SPDX-License-Identifier: MIT */
/* PLE component qualification only: synthetic residual/history, no model generation. */
#include "ple_fixture.h"
#include "lie/qwen_ple_weights.h"
#include <cuda_runtime_api.h>
#include <cuda.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if(!(x)) { fprintf(stderr,"Check failed at %d: %s\n",__LINE__,#x);exit(2); } } while(0)
#define CUDA(x) do { cudaError_t rc=(x);if(rc!=cudaSuccess) { fprintf(stderr,"CUDA at %d: %s\n",__LINE__,cudaGetErrorString(rc));exit(3); } } while(0)
#define DRIVER(x) do { CUresult rc=(x);if(rc!=CUDA_SUCCESS) { const char *why;cuGetErrorString(rc,&why);fprintf(stderr,"Driver at %d: %s\n",__LINE__,why);exit(3); } } while(0)
extern cudaError_t lie_test_qmm_envelope(const void*,const void*,unsigned,unsigned,unsigned,unsigned,unsigned,void*,cudaStream_t);
static cudaStream_t stream;static void *allocations[1024];static unsigned allocated;static lie_error error;static uint64_t device_bytes;static double bound_ratio;
static void ok(lie_status s) { if(s!=LIE_OK)fprintf(stderr,"LIE: %s\n",error.message);CHECK(s==LIE_OK); }
static lie_cuda_span device(size_t n) { if(!n)return (lie_cuda_span){0};void *p;CHECK(allocated<1024);CUDA(cudaMalloc(&p,n));allocations[allocated++]=p;device_bytes+=n;return (lie_cuda_span){p,n}; }
static lie_cuda_span sub(lie_cuda_span s,size_t at,size_t n) { CHECK(at<=s.bytes && n<=s.bytes-at);return (lie_cuda_span){(char*)s.data+at,n}; }
static void upload(lie_cuda_span s,const void *p,size_t n) { CHECK(n<=s.bytes);if(n)CUDA(cudaMemcpyAsync(s.data,p,n,cudaMemcpyHostToDevice,stream));CUDA(cudaStreamSynchronize(stream)); }
static void *readback(lie_cuda_span s) { void *p=malloc(s.bytes?s.bytes:1);CHECK(p);if(s.bytes)CUDA(cudaMemcpyAsync(p,s.data,s.bytes,cudaMemcpyDeviceToHost,stream));CUDA(cudaStreamSynchronize(stream));return p; }
static void same(lie_cuda_span s,const void *want,const char *label) { unsigned char *p=readback(s);if(memcmp(p,want,s.bytes)) { size_t i=0;while(i<s.bytes && p[i]==((const unsigned char*)want)[i])++i;fprintf(stderr,"%s mismatch byte %zu/%llu: %02x != %02x\n",label,i,(unsigned long long)s.bytes,p[i],((const unsigned char*)want)[i]);exit(2); }free(p); }
static void exact(lie_cuda_span a,lie_cuda_span b,const char *label) { CHECK(a.bytes==b.bytes);void *p=readback(b);same(a,p,label);free(p); }
static void fill(lie_cuda_span s,unsigned byte) { if(s.bytes)CUDA(cudaMemsetAsync(s.data,byte,s.bytes,stream)); }
static void flag(lie_cuda_span s,unsigned wanted) { unsigned *p=readback(s);if(*p!=wanted)fprintf(stderr,"Flag %u != %u\n",*p,wanted);CHECK(*p==wanted);free(p); }
static void sentinel(lie_cuda_span s) { unsigned char *p=readback(s);for(size_t j=0;j<s.bytes;++j)CHECK(p[j]==0xa5);free(p); }
static uint16_t bf16(float v) { uint32_t u;memcpy(&u,&v,4);u+=0x7fff+((u>>16)&1);return (uint16_t)(u>>16); }
static void pattern(unsigned char *p,const lie_affine4_layout *l,unsigned seed) {
    for(size_t i=0;i<l->words_bytes;++i)p[i]=(unsigned char)(i*73+i/11+seed*31);
    for(size_t i=0;i<(size_t)l->rows*(l->columns/32);++i) { ((uint16_t*)(p+l->scales_offset))[i]=bf16((float)(1+(i+seed)%5)/512);((uint16_t*)(p+l->biases_offset))[i]=bf16(-((float)((i+seed)%7)+4)/512); }
}
static void projection(lie_cuda_qmm_args q,lie_cuda_span raw) {
    lie_cuda_span bits=q.output;size_t cells=(size_t)q.m*q.n;q.output=device(cells*4);q.output_f32=1;lie_cuda_span oracle=device(cells*16);
    ok(lie_cuda_qmm_enqueue_summed(&q,&error));CUDA(lie_test_qmm_envelope(raw.data,q.x.data,q.m,q.n,q.k,q.input_stride,q.mode,oracle.data,stream));
    float *v=readback(q.output);double *o=readback(oracle);uint16_t *b=readback(bits);double amplitude=0;
    for(size_t i=0;i<cells;++i) { double delta=fabs(v[i]-o[2*i]),bound=o[2*i+1];CHECK(isfinite(v[i]) && isfinite(bound) && delta<=bound && b[i]==bf16(v[i]));if(delta/bound>bound_ratio)bound_ratio=delta/bound;if(fabs(v[i])>amplitude)amplitude=fabs(v[i]); }
    CHECK(amplitude>0);free(v);free(o);free(b);
}
static void reference(lie_cuda_ple_args a,const char *directory) {
    /* Retained original cubin is specifically SCALE=1; never use it as an
     * oracle for another checkpoint scale. A matching capture is required. */
    CHECK(a.embedding_scale==1.f);
    const char *hash[]={"J4Q6RONPHO34VHV6VZ2GV5EIRTAJB5XCG2OGGPJ7MDPZ6YQO6L7Q","MEEKMVZSZLX7TYPDCDHOATQ3575S43FGSIKFLP3V6EJS4SNGH4BQ","42QFTDUMNVGGN3KXHB7T3N7RNJK5EHFTL7SFDXGTBOHTAL4VTDZQ"};
    const char *name[]={"_ple_embed","_ple_gate","_ple_conv"};CUmodule modules[3];CUfunction funcs[3];
    for(unsigned i=0;i<3;++i) { char path[1024];int n=snprintf(path,sizeof(path),"%s/%s/%s.cubin",directory,hash[i],name[i]);CHECK(n>0 && (size_t)n<sizeof(path));DRIVER(cuModuleLoad(&modules[i],path));DRIVER(cuModuleGetFunction(&funcs[i],modules[i],name[i])); }
    lie_cuda_span *b=a.buffers;void *scratch=NULL;
    void *embed[]={&b[LIE_PLE_WORDS].data,&b[LIE_PLE_SCALES].data,&b[LIE_PLE_BIASES].data,&b[LIE_PLE_X].data,&b[LIE_PLE_XS].data,&scratch,&scratch};
    DRIVER(cuLaunchKernel(funcs[0],a.rows,a.heads,1,32,1,1,128,(CUstream)stream,embed,NULL));
    ok(lie_cuda_qmm_enqueue_summed(&a.key,&error));ok(lie_cuda_qmm_enqueue_summed(&a.value,&error));
    void *gate[]={&b[LIE_PLE_KEYS].data,&b[LIE_PLE_VALUES].data,&b[LIE_PLE_H].data,&b[LIE_PLE_NK].data,&b[LIE_PLE_NQ].data,&b[LIE_PLE_GATED].data,&b[LIE_PLE_PSS].data,&a.epsilon,&scratch,&scratch};
    DRIVER(cuLaunchKernel(funcs[1],a.rows,1,1,128,1,1,16,(CUstream)stream,gate,NULL));
    void *conv[]={&b[LIE_PLE_GATED].data,&b[LIE_PLE_PSS].data,&b[LIE_PLE_NC].data,&b[LIE_PLE_TAIL].data,&b[LIE_PLE_CW].data,&b[LIE_PLE_H].data,&b[LIE_PLE_OUT].data,&b[LIE_PLE_NROW].data,&a.epsilon,&a.rows,&scratch,&scratch};
    DRIVER(cuLaunchKernel(funcs[2],a.rows,a.dims*a.streams/512,1,128,1,1,0,(CUstream)stream,conv,NULL));CUDA(cudaStreamSynchronize(stream));
    for(unsigned i=0;i<3;++i)DRIVER(cuModuleUnload(modules[i]));
}
static void prefix_checks(lie_cuda_ple_args *a) {
    lie_cuda_span out=device(a->buffers[LIE_PLE_TAIL].bytes);size_t rb=(size_t)a->dims*a->streams*2,nt=(a->taps-1)*a->dilation;
    unsigned char *tail=readback(a->buffers[LIE_PLE_TAIL]),*rows=readback(a->buffers[LIE_PLE_NROW]),*want=malloc(out.bytes);CHECK(want);
    for(unsigned keep=0;keep<=a->rows;++keep) {
        for(size_t row=0;row<nt;++row)memcpy(want+row*rb,row+keep<nt?tail+(row+keep)*rb:rows+(row+keep-nt)*rb,rb);
        fill(out,0xa5);ok(lie_cuda_ple_prefix_enqueue(a,keep,out,&error));same(out,want,"accepted tail");
    }
    unsigned bad=1;upload(a->buffers[LIE_PLE_STATUS],&bad,4);fill(out,0xa5);ok(lie_cuda_ple_prefix_enqueue(a,a->rows,out,&error));sentinel(out);bad=0;upload(a->buffers[LIE_PLE_STATUS],&bad,4);free(tail);free(rows);free(want);
}
static void chunks(lie_cuda_ple_args *a,const void *baseline) {
    lie_cuda_span tail=a->buffers[LIE_PLE_TAIL];
    const unsigned row_spans[]={LIE_PLE_WORDS,LIE_PLE_SCALES,LIE_PLE_BIASES,LIE_PLE_X,LIE_PLE_XS,LIE_PLE_KEYS,LIE_PLE_VALUES,LIE_PLE_H,LIE_PLE_GATED,LIE_PLE_PSS,LIE_PLE_OUT,LIE_PLE_NROW};
    for(unsigned at=0;at<a->rows;) { unsigned n=at?7:1;if(n>a->rows-at)n=a->rows-at;lie_cuda_ple_args b=*a;b.rows=b.key.m=b.value.m=n;b.buffers[LIE_PLE_TAIL]=tail;
        for(unsigned i=0;i<sizeof(row_spans)/sizeof(*row_spans);++i) { unsigned k=row_spans[i];size_t rb=a->buffers[k].bytes/a->rows;b.buffers[k]=sub(a->buffers[k],at*rb,n*rb); }
        lie_test_ple_connect(&b);ok(lie_cuda_ple_enqueue(&b,&error));lie_cuda_span next=device(tail.bytes);ok(lie_cuda_ple_prefix_enqueue(&b,n,next,&error));tail=next;at+=n;
    }
    flag(a->buffers[LIE_PLE_STATUS],0);same(a->buffers[LIE_PLE_OUT],baseline,"chunk output");
}
int main(int argc,char **argv) {
    CHECK(argc==5);unsigned original=strcmp(argv[1],"synthetic")!=0,mode=!strcmp(argv[2],"prefill"),rows=0;
    CHECK(mode || !strcmp(argv[2],"decode"));for(unsigned n=1;n<=33;++n) { char s[8];snprintf(s,sizeof(s),"%u",n);if(!strcmp(argv[3],s))rows=n; }CHECK(rows==1 || rows==7 || rows==33);
    lie_weight_index *idx=NULL;lie_qwen_ple_weights *weights=NULL;lie_qwen_ple_weight_layout wl={0};lie_qwen_norm_convention norm={0};lie_affine4_gather_stats stats={0};
    lie_qwen_mlx_config c={.hidden=2560,.hc_streams=4,.ple_dim=2560,.ngram_size=3,.ngram_heads=8,.ple_kernel=4,.rms_epsilon=1e-6};
    if(original) { ok(lie_weight_index_open(argv[1],&idx,&error));ok(lie_qwen_mlx_config_load(idx,&c,&error));ok(lie_qwen_ple_weights_open(idx,&c,0,&weights,&error));ok(lie_qwen_ple_weights_layout(weights,&wl,&error));ok(lie_qwen_ple_weights_check(weights,&error));ok(lie_qwen_norm_detect(idx,&c,&norm,&error)); }
    CHECK(c.hidden==2560 && c.hc_streams==4 && c.ple_dim==2560 && c.ngram_size==3 && c.ngram_heads==8 && c.ple_kernel==4);
    CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));lie_cuda_ple_args a=lie_test_ple_make(rows,2560,4,16,160,4,3,mode,stream,device);a.epsilon=(float)c.rms_epsilon;lie_cuda_span *b=a.buffers;
    if(weights)ok(lie_qwen_ple_weights_scale(weights,&a.embedding_scale,&error));
    lie_affine4_layout gl;ok(lie_affine4_plan(rows*16,160,0,&gl,&error));unsigned char *gather=malloc(gl.bytes);CHECK(gather);
    if(weights) {
        size_t need;ok(lie_qwen_ple_weights_gather_layout(weights,rows*16,&gl,&need,&error));void *scratch=malloc(need);uint64_t *ids=malloc((size_t)rows*16*8);CHECK(scratch&&ids);int32_t tokens[33],history[]={248044,248044};
        for(unsigned i=0;i<rows;++i)tokens[i]=i%7<3?248044:(int32_t)((i*7919)%248320);
        ok(lie_qwen_ngram_ids(lie_qwen_ple_weights_ngram(weights),history,tokens,rows,ids,rows*16,&error));ok(lie_qwen_ple_weights_gather(weights,ids,rows*16,gather,gl.bytes,scratch,need,&stats,&error));free(scratch);free(ids);
    } else pattern(gather,&gl,7);
    upload(b[LIE_PLE_WORDS],gather,gl.words_bytes);upload(b[LIE_PLE_SCALES],gather+gl.scales_offset,b[LIE_PLE_SCALES].bytes);upload(b[LIE_PLE_BIASES],gather+gl.biases_offset,b[LIE_PLE_BIASES].bytes);free(gather);
    lie_cuda_span raw[2];lie_cuda_qmm_args *q[]={&a.key,&a.value};
    for(unsigned i=0;i<2;++i) {
        lie_affine4_layout lr,lf;ok(lie_affine4_plan(q[i]->n,q[i]->k,0,&lr,&error));ok(lie_affine4_plan(q[i]->n,q[i]->k,1,&lf,&error));
        unsigned char *p=malloc(lr.bytes),*packed=malloc(lf.bytes);CHECK(p&&packed);if(weights)ok(lie_qwen_ple_weights_matrix(weights,i,p,lr.bytes,&error));else pattern(p,&lr,i);
        raw[i]=device(lr.bytes);upload(raw[i],p,lr.bytes);ok(lie_affine4_pack(lr.rows,lr.columns,p,lr.bytes,packed,lf.bytes,&error));
        upload(q[i]->words,packed,lf.words_bytes);upload(q[i]->scales,packed+lf.scales_offset,q[i]->scales.bytes);upload(q[i]->biases,packed+lf.biases_offset,q[i]->biases.bytes);free(p);free(packed);
    }
    size_t wide=(size_t)a.dims*a.streams;
    if(weights) { unsigned char *p=malloc(wl.parameter_bytes);CHECK(p);ok(lie_qwen_ple_weights_parameters(weights,norm.mode,p,wl.parameter_bytes,&error));upload(b[LIE_PLE_NK],p,wide*4);upload(b[LIE_PLE_NQ],p+wl.query_norm_offset,wide*4);upload(b[LIE_PLE_NC],p+wl.conv_norm_offset,wide*4);upload(b[LIE_PLE_CW],p+wl.conv_offset,wide*8);free(p); }
    else { float *p=malloc(wide*4);uint16_t *w=malloc(wide*8);CHECK(p&&w);for(size_t i=0;i<wide;++i)p[i]=.5f+(float)(i%97)/128;for(size_t i=0;i<wide*4;++i)w[i]=bf16(((int)(i%7)-3)/32.f);
        upload(b[LIE_PLE_NK],p,wide*4);upload(b[LIE_PLE_NQ],p,wide*4);upload(b[LIE_PLE_NC],p,wide*4);upload(b[LIE_PLE_CW],w,wide*8);free(p);free(w); }
    const unsigned inputs[]={LIE_PLE_H,LIE_PLE_TAIL};
    for(unsigned j=0;j<2;++j) { lie_cuda_span s=b[inputs[j]];uint16_t *p=malloc(s.bytes);CHECK(p);for(size_t i=0;i<s.bytes/2;++i)p[i]=bf16(((int)((i*73+i/97+j)%257)-128)/128.f);upload(s,p,s.bytes);free(p); }fill(b[LIE_PLE_UPSTREAM_STATUS],0);
    lie_cuda_span *all[27];lie_test_ple_spans(&a,all);void *immutable[27]={0};
    for(unsigned i=0;i<27;++i)if(i<=LIE_PLE_BIASES || (i>=LIE_PLE_H && i<=LIE_PLE_TAIL) || i>=LIE_PLE_BUFFER_COUNT)immutable[i]=readback(*all[i]);
    ok(lie_cuda_ple_enqueue(&a,&error));flag(b[LIE_PLE_STATUS],0);void *baseline=readback(b[LIE_PLE_OUT]);
    lie_cuda_ple_args ref=a;const unsigned outputs[]={LIE_PLE_X,LIE_PLE_XS,LIE_PLE_KEYS,LIE_PLE_VALUES,LIE_PLE_GATED,LIE_PLE_PSS,LIE_PLE_OUT,LIE_PLE_NROW};
    for(unsigned i=0;i<sizeof(outputs)/sizeof(*outputs);++i)ref.buffers[outputs[i]]=device(b[outputs[i]].bytes);
    lie_test_ple_connect(&ref);reference(ref,argv[4]);
    for(unsigned i=0;i<sizeof(outputs)/sizeof(*outputs);++i) { char label[32];snprintf(label,sizeof(label),"reference buffer %u",outputs[i]);exact(b[outputs[i]],ref.buffers[outputs[i]],label); }
    projection(a.key,raw[0]);projection(a.value,raw[1]);prefix_checks(&a);chunks(&a,baseline);
    cudaGraph_t graph;cudaGraphExec_t exec;CUDA(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));ok(lie_cuda_ple_enqueue(&a,&error));CUDA(cudaStreamEndCapture(stream,&graph));CUDA(cudaGraphInstantiate(&exec,graph,0));
    for(unsigned i=0;i<2;++i)CUDA(cudaGraphLaunch(exec,stream));
    flag(b[LIE_PLE_STATUS],0);same(b[LIE_PLE_OUT],baseline,"graph output");
    const unsigned poison[]={LIE_PLE_SCALES,LIE_PLE_NK,LIE_PLE_CW,LIE_PLE_TAIL,LIE_PLE_H};const unsigned expected[]={LIE_PLE_EMBED,LIE_PLE_GATE,LIE_PLE_CONV,LIE_PLE_CONV,LIE_PLE_GATE};
    for(unsigned i=0;i<5;++i) {
        size_t n=poison[i]==LIE_PLE_NK?4:2;lie_cuda_span cell=sub(b[poison[i]],0,n);void *saved=readback(cell);float nf=NAN;uint16_t nb=0x7fc0;upload(cell,n==4?(void*)&nf:(void*)&nb,n);fill(b[LIE_PLE_OUT],0xa5);
        CUDA(cudaGraphLaunch(exec,stream));flag(b[LIE_PLE_STATUS],expected[i]);if(expected[i]!=LIE_PLE_CONV)sentinel(b[LIE_PLE_OUT]);upload(cell,saved,n);free(saved);
        CUDA(cudaGraphLaunch(exec,stream));flag(b[LIE_PLE_STATUS],0);same(b[LIE_PLE_OUT],baseline,"fault recovery");
    }
    unsigned stop=1;upload(b[LIE_PLE_UPSTREAM_STATUS],&stop,4);fill(b[LIE_PLE_OUT],0xa5);CUDA(cudaGraphLaunch(exec,stream));flag(b[LIE_PLE_STATUS],LIE_PLE_UPSTREAM);sentinel(b[LIE_PLE_OUT]);
    lie_cuda_ple_args blocked=lie_test_ple_make(1,2560,4,16,160,4,3,mode,stream,device);upload(blocked.buffers[LIE_PLE_UPSTREAM_STATUS],&stop,4);fill(blocked.buffers[LIE_PLE_OUT],0xa5);ok(lie_cuda_ple_enqueue(&blocked,&error));flag(blocked.buffers[LIE_PLE_STATUS],LIE_PLE_UPSTREAM);sentinel(blocked.buffers[LIE_PLE_OUT]);
    lie_cuda_span blocked_tail=device(blocked.buffers[LIE_PLE_TAIL].bytes);fill(blocked_tail,0xa5);ok(lie_cuda_ple_prefix_enqueue(&blocked,1,blocked_tail,&error));sentinel(blocked_tail);
    stop=0;upload(b[LIE_PLE_UPSTREAM_STATUS],&stop,4);CUDA(cudaGraphLaunch(exec,stream));flag(b[LIE_PLE_STATUS],0);same(b[LIE_PLE_OUT],baseline,"upstream recovery");
    for(unsigned i=0;i<27;++i)if(immutable[i]) { same(*all[i],immutable[i],"immutable input");free(immutable[i]); }
    printf("{\"scope\":\"%s-PLE-component\",\"rows\":%u,\"prefill\":%u,\"payload_bytes\":%llu,\"metadata_bytes\":%llu,\"norm_calibration_bytes\":%llu,\"table_bytes\":%llu,\"gather_rows\":%llu,\"gather_unique_rows\":%llu,\"gather_read_calls\":%llu,\"gather_source_bytes\":%llu,\"captured_reference_exact\":true,\"projection_bound_ratio\":%.9g,\"prefix_chunk_graph_exact\":true,\"fault_recovery\":true,\"uninitialized_guard\":true,\"inputs_immutable\":true,\"cumulative_device_allocation_bytes\":%llu}\n",original?"original-weight":"synthetic",rows,mode,(unsigned long long)wl.payload_bytes,(unsigned long long)wl.metadata_bytes,(unsigned long long)norm.payload_bytes,(unsigned long long)wl.table_bytes,(unsigned long long)stats.rows,(unsigned long long)stats.unique_rows,(unsigned long long)stats.read_calls,(unsigned long long)stats.source_bytes,bound_ratio,(unsigned long long)device_bytes);
    free(baseline);CUDA(cudaGraphExecDestroy(exec));CUDA(cudaGraphDestroy(graph));while(allocated) { CUDA(cudaFree(allocations[--allocated])); }CUDA(cudaStreamDestroy(stream));lie_qwen_ple_weights_close(&weights);lie_weight_index_close(&idx);
    puts("CUDA PLE: PASS (NOT FULL-MODEL INFERENCE; NOT PERFORMANCE)");return 0;
}
