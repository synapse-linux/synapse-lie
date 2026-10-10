/* SPDX-License-Identifier: MIT */
/* Selection only on synthetic GPU scores; not context/model qualification. */
#include "lie/cuda_qsa.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"Check failed at %d: %s\n",__LINE__,#x);exit(2); } } while (0)
#define CUDA(x) do { cudaError_t r=(x);if (r!=cudaSuccess) { fprintf(stderr,"CUDA at %d: %s\n",__LINE__,cudaGetErrorString(r));exit(3); } } while (0)
extern cudaError_t lie_test_qsa_reference(const lie_cuda_qsa_select_args *,void *);
extern cudaError_t lie_test_qsa_fill(void *,unsigned,unsigned,unsigned,cudaStream_t);
static cudaStream_t stream;static lie_error error;static unsigned cases;
static void ok(lie_status s) { if (s!=LIE_OK) fprintf(stderr,"LIE: %s\n",error.message);CHECK(s==LIE_OK); }
static lie_cuda_span device(size_t n) { void *p=NULL;CUDA(cudaMalloc(&p,n));return (lie_cuda_span){p,n}; }
static void drop(lie_cuda_span p) { CUDA(cudaFree(p.data)); }
static lie_cuda_span row(lie_cuda_span a,size_t at) { CHECK(at<a.bytes);return (lie_cuda_span){(char*)a.data+at,a.bytes-at}; }
static void upload(lie_cuda_span a,const void *p,size_t n) { CHECK(n<=a.bytes);CUDA(cudaMemcpyAsync(a.data,p,n,cudaMemcpyHostToDevice,stream));CUDA(cudaStreamSynchronize(stream)); }
static void *readback(lie_cuda_span a) { void *p=malloc(a.bytes);CHECK(p);CUDA(cudaMemcpyAsync(p,a.data,a.bytes,cudaMemcpyDeviceToHost,stream));CUDA(cudaStreamSynchronize(stream));return p; }
static void exact(lie_cuda_span a,lie_cuda_span b) {
    CHECK(a.bytes==b.bytes);unsigned char *p=readback(a),*q=readback(b);
    if (memcmp(p,q,a.bytes)) for (size_t i=0;i<a.bytes;++i) if (p[i]!=q[i]) { fprintf(stderr,"QSA exact mismatch at byte %zu: %02x vs %02x\n",i,p[i],q[i]);break; }
    CHECK(!memcmp(p,q,a.bytes));free(p);free(q);
}
static void outputs(lie_cuda_qsa_select_args *a,lie_cuda_qsa_select_sizes s) { a->ids=device(s.ids);a->counts=device(s.counts);a->sparse=device(s.sparse);a->status=device(s.status); }
static void release(lie_cuda_qsa_select_args a) { drop(a.ids);drop(a.counts);drop(a.sparse);drop(a.status); }
static void reset(lie_cuda_qsa_select_args a) {
    lie_cuda_span spans[]={a.ids,a.counts,a.sparse,a.status};for (unsigned i=0;i<4;++i) CUDA(cudaMemsetAsync(spans[i].data,0xa5,spans[i].bytes,stream));
}
static void equal(lie_cuda_qsa_select_args a,lie_cuda_qsa_select_args b) { exact(a.ids,b.ids);exact(a.counts,b.counts);exact(a.sparse,b.sparse);exact(a.status,b.status); }
static void validate_result(lie_cuda_qsa_select_args a,unsigned pos) {
    int *ids=readback(a.ids),*counts=readback(a.counts),*sparse=readback(a.sparse);unsigned *status=readback(a.status);
    for (unsigned r=0;r<a.rows;++r) {
        CHECK(!status[r]);unsigned end=pos+r+1,complete=end/a.ratio,sp=complete>a.budget/a.ratio;
        CHECK(sparse[r]==(int)sp && counts[r]==(int)(sp?a.budget+end%a.ratio:end));
        if (sp) for (int j=0;j<counts[r];++j) { int v=ids[(size_t)r*(a.budget+a.ratio)+j];CHECK(v>=0 && (unsigned)v<end);if (j) CHECK(v>ids[(size_t)r*(a.budget+a.ratio)+j-1]); }
    }
    free(status);free(sparse);free(counts);free(ids);
}
static void oracle(lie_cuda_qsa_select_args a,lie_cuda_qsa_select_args ref,lie_cuda_span heap) {
    reset(a);reset(ref);ok(lie_cuda_qsa_select_enqueue(&a,&error));CUDA(lie_test_qsa_reference(&ref,heap.data));equal(a,ref);
}
static void fault_case(lie_cuda_qsa_select_args a,lie_cuda_qsa_select_args ref,lie_cuda_span heap,unsigned pos) {
    /* Last consumed score of row zero: no valid ID output may escape that row. */
    if ((pos+1)/a.ratio>a.budget/a.ratio) {
        size_t at=((pos+1)/a.ratio-1)*4;lie_cuda_span target=row(a.scores,at);target.bytes=4;void *saved=readback(target);
        const unsigned invalid[]={0x7fc00000,0x7f800000,0xff800000};
        for (unsigned i=0;i<3;++i) { upload(target,invalid+i,4);oracle(a,ref,heap);unsigned *status=readback(a.status);CHECK(status[0]==LIE_QSA_SCORE_FAULT);free(status); }
        upload(target,saved,4);free(saved);
    }
    unsigned bad[]={a.context-a.rows+1,0xffffffffu};
    for (unsigned i=0;i<2;++i) {
        upload(a.position,bad+i,4);oracle(a,ref,heap);unsigned *status=readback(a.status);for (unsigned r=0;r<a.rows;++r) CHECK(status[r]==LIE_QSA_POSITION_FAULT);free(status);
    }
    upload(a.position,&pos,4);oracle(a,ref,heap);validate_result(a,pos);
}
static void run(unsigned capacity,unsigned context,unsigned rows,unsigned pos,unsigned ratio,unsigned budget,unsigned pattern) {
    lie_cuda_qsa_select_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=rows,.capacity=capacity,.context=context,.budget=budget,.ratio=ratio,.stream=stream};
    lie_cuda_qsa_select_sizes s;ok(lie_cuda_qsa_select_layout(&a,&s,&error));a.position=device(4);a.scores=device(s.scores);outputs(&a,s);upload(a.position,&pos,4);
    CUDA(lie_test_qsa_fill(a.scores.data,rows,s.blocks,pattern,stream));
    /* Dense scores and sparse padding are outside the consumed score prefix. */
    unsigned nan=0x7fc00000;
    for (unsigned r=0;r<rows;++r) {
        unsigned complete=(pos+r+1)/ratio,unused=complete<=s.top?0:complete;
        if (unused<s.blocks) upload(row(a.scores,((size_t)r*s.blocks+unused)*4),&nan,4);
    }
    void *input=readback(a.scores);
    lie_cuda_qsa_select_args ref=a;outputs(&ref,s);lie_cuda_span heap=device((size_t)rows*s.top*8);oracle(a,ref,heap);validate_result(a,pos);
    /* Cross the launch-bound threshold with unchanged position/scores. */
    if (context==131072 && capacity>context) { lie_cuda_qsa_select_args other=a;other.context++;reset(a);ok(lie_cuda_qsa_select_enqueue(&other,&error));equal(a,ref); }
    reset(a);lie_cuda_span part_position=device(4);
    for (unsigned at=0;at<rows;) {
        unsigned n=at?7:1;if (n>rows-at) n=rows-at;lie_cuda_qsa_select_args part=a;part.rows=n;part.position=part_position;unsigned p=pos+at;upload(part.position,&p,4);
        part.scores=row(a.scores,(size_t)at*s.blocks*4);part.ids=row(a.ids,(size_t)at*s.id_width*4);part.counts=row(a.counts,at*4);part.sparse=row(a.sparse,at*4);part.status=row(a.status,at*4);
        ok(lie_cuda_qsa_select_enqueue(&part,&error));at+=n;
    }
    equal(a,ref);cudaGraph_t graph;cudaGraphExec_t exec;CUDA(cudaStreamSynchronize(stream));CUDA(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
    ok(lie_cuda_qsa_select_enqueue(&a,&error));CUDA(cudaStreamEndCapture(stream,&graph));CUDA(cudaGraphInstantiate(&exec,graph,0));reset(a);CUDA(cudaGraphLaunch(exec,stream));CUDA(cudaGraphLaunch(exec,stream));equal(a,ref);
    /* Captured nodes must consume the current device position, including refusal. */
    unsigned bad=0xffffffffu;upload(a.position,&bad,4);reset(a);reset(ref);CUDA(cudaGraphLaunch(exec,stream));CUDA(lie_test_qsa_reference(&ref,heap.data));equal(a,ref);upload(a.position,&pos,4);
    fault_case(a,ref,heap,pos);void *after=readback(a.scores);CHECK(!memcmp(input,after,a.scores.bytes));free(after);free(input);
    unsigned *p=readback(a.position);CHECK(*p==pos);free(p);
    printf("{\"scope\":\"qsa-selection-synthetic-scores\",\"capacity\":%u,\"context_bound\":%u,\"rows\":%u,\"position\":%u,\"ratio\":%u,\"budget\":%u,\"pattern\":%u,\"tiled\":%u,\"ids_exact\":true,\"chunk_exact\":true,\"graph_exact\":true,\"faults_checked\":true,\"inputs_immutable\":true}\n",capacity,context,rows,pos,ratio,budget,pattern,s.tiled);fflush(stdout);++cases;
    CUDA(cudaGraphExecDestroy(exec));CUDA(cudaGraphDestroy(graph));release(ref);release(a);drop(heap);drop(part_position);drop(a.position);drop(a.scores);
}
int main(int argc,char **argv) {
    CHECK(argc==2 && (!strcmp(argv[1],"small") || !strcmp(argv[1],"long") || !strcmp(argv[1],"geometry")));CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    if (!strcmp(argv[1],"small")) {
        run(2048,2048,1,0,4,2048,0);
        for (unsigned pattern=0;pattern<5;++pattern) run(4096,4096,7,2046,4,2048,pattern);
        run(16384,16384,33,16351,4,2048,0);run(65536,65536,7,65529,4,2048,4);
        run(1024,1024,1,1023,1,32,2);run(16385,16385,7,16378,32,2048,4);
    } else if(!strcmp(argv[1],"geometry")) {
        run(262144,262144,1,262143,4,2048,0);
        run(262144,262144,64,262080,4,2048,4);
        run(262144,262144,64,262080,4,2048,1);
    } else {
        for (unsigned pattern=0;pattern<5;++pattern) run(1048576,131072,7,131065,4,2048,pattern);
        run(262144,262144,33,262111,4,2048,0);run(1048576,1048576,7,1048569,4,2048,0);
        run(98309,98309,7,98302,3,2049,4);
        /* Row count selects the original long-tile geometry. All-equal scores
         * place TOP in the first tile; descending/ascending inputs exercise
         * the full listing and its early-stop boundary. Chunked launches then
         * select the other geometry over exactly the same rows and scores. */
        run(262144,262144,63,262081,4,2048,1);
        for(unsigned pattern=0;pattern<5;++pattern)
            run(262144,262144,64,262080,4,2048,pattern);
        run(262144,262144,65,262079,4,2048,2);
        run(1048576,1048576,256,1048320,4,2048,3);
    }
    CUDA(cudaStreamDestroy(stream));printf("CUDA QSA selection: %u cases PASS (NOT MODEL CONTEXT OR PERFORMANCE)\n",cases);return 0;
}
