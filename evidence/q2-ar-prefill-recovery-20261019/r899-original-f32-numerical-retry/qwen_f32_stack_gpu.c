/* SPDX-License-Identifier: MIT */
/* Standalone qualification client, not a model/serving path. A separately
 * admitted runner must bind its input, binary, numerical images and device.
 * Uses actual shared C17 owners and existing F32 HIP leaves; no SDK headers,
 * CPU model forward, new numerical kernel, timing or automatic admission. */
#define _POSIX_C_SOURCE 200809L
#include "lie/hip_gpu_graphs.h"
#include "lie/hip_gpu_resources.h"
#include "lie/hip_gpu_transfers.h"
#include "lie/hip_qwen_matrix.h"
#include "lie/hip_qwen_small.h"
#include "lie/qwen_blas.h"
#include "lie/qwen_matrix.h"
#include "qwen_f32_stack_oracle.h"
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum {K=2560, GUARD=16, TAIL_BYTES=4096};
static const float canary=-7.25f;
typedef struct {
    lie_matrix_runtime *matrix;
    lie_qwen_dense_route route;
    lie_matrix_plan plan;
    const float *weights, *input;
    float *output;
    uint32_t m, rows;
    void *stream;
    unsigned body_calls;
} fixture;

static lie_status body(void *opaque,lie_error *error) {
    fixture *f=opaque;++f->body_calls;
    if(f->route==LIE_QWEN_DENSE_F32_BLAS)
        return lie_matrix_runtime_execute(f->matrix,&f->plan,f->weights,
                                           f->input,f->output,error);
    if(f->route==LIE_QWEN_DENSE_SMALL && lie_hip_qwen_small_gemm(
        f->weights,LIE_GGUF_F32,f->input,f->output,f->rows,f->m,K,f->stream))
        return LIE_OK;
    if(error)snprintf(error->message,sizeof(error->message),
                      "Original F32 projection enqueue failed");
    return LIE_BACKEND_FAILED;
}

static bool allowed_rows(const char *text,uint32_t *out) {
    if(!text||!*text||strspn(text,"0123456789")!=strlen(text))return false;
    errno=0;char *end=NULL;uintmax_t value=strtoumax(text,&end,10);
    if(errno||!end||*end)return false;
    switch(value){case 1:case 2:case 4:case 8:case 9:case 16:case 32:case 2048:
        *out=(uint32_t)value;return true;default:return false;}
}

static bool save_array(const char *prefix,unsigned epoch,const char *kind,
                       const void *data,size_t count,size_t width) {
    char path[4096];int n=snprintf(path,sizeof(path),"%s-epoch%u-%s",prefix,epoch,kind);
    if(n<0||(size_t)n>=sizeof(path))return false;
    FILE *file=fopen(path,"wbx");if(!file)return false;
    bool ok=fwrite(data,width,count,file)==count;
    if(fclose(file)!=0)ok=false;
    return ok;
}

/* No GGUF/model parser here. The admitted runner supplies one bounded,
 * hash-verified original-F32 stack with exact shape and byte extent. */
static float *read_weights(const char *path,size_t count) {
    int fd=open(path,O_RDONLY|O_CLOEXEC|O_NOFOLLOW);if(fd<0)return NULL;
    struct stat st;
    if(fstat(fd,&st)||!S_ISREG(st.st_mode)||st.st_size<0||
       (uintmax_t)st.st_size!=(uintmax_t)count*sizeof(float)){
        close(fd);return NULL;
    }
    FILE *file=fdopen(fd,"rb");if(!file){close(fd);return NULL;}
    float *weights=calloc(count+TAIL_BYTES/sizeof(float),sizeof(float));
    bool ok=weights && fread(weights,sizeof(float),count,file)==count;
    if(fclose(file)!=0)ok=false;
    if(ok)for(size_t i=0;i<count;++i)if(!isfinite(weights[i])){ok=false;break;}
    if(!ok){free(weights);return NULL;}
    return weights;
}

int main(int argc,char **argv) {
    if(argc!=6){
        fprintf(stderr,"Usage: %s original-f32.bin router|alpha-beta rows prefill|decode|batch output-prefix\n",argv[0]);
        return 2;
    }
    uint32_t m=strcmp(argv[2],"router")==0?513u:
               strcmp(argv[2],"alpha-beta")==0?96u:0u,rows=0;
    bool prefill=strcmp(argv[4],"prefill")==0;
    bool batch=strcmp(argv[4],"batch")==0;
    if(!m||!allowed_rows(argv[3],&rows)||
       (!prefill&&!batch&&strcmp(argv[4],"decode")!=0)||
       !*argv[5]||strlen(argv[5])>4000){
        fputs("Invalid original-F32 fixture geometry or regime\n",stderr);return 2;
    }
    const size_t wc=(size_t)m*K,xc=(size_t)rows*K,yc=(size_t)rows*m;
    const size_t wb=wc*sizeof(float)+TAIL_BYTES,xb=xc*sizeof(float)+TAIL_BYTES;
    const size_t yb=(yc+2*GUARD)*sizeof(float);
    float *weights=read_weights(argv[1],wc);
    float *input=calloc(xc+TAIL_BYTES/sizeof(float),sizeof(float));
    float *sentinel=malloc(yb);
    double *reference=calloc(yc,sizeof(double));
    if(!weights||!input||!sentinel||!reference){
        fputs("Original F32 input must be finite, regular and exact-sized; host allocation must succeed\n",stderr);
        free(weights);free(input);free(sentinel);free(reference);return 2;
    }
    lie_gpu_resources *resources=NULL;lie_gpu_transfers *transfers=NULL;
    lie_gpu_graphs *graphs=NULL;lie_matrix_runtime *matrix=NULL;
    void *stream=NULL,*dw=NULL,*dx=NULL,*dy=NULL,*readback=NULL;
    lie_error error={0};fixture f={0};int result=1;
#define RUN(what,expr) do {if((expr)!=LIE_OK){ \
    fprintf(stderr,"%s: %s\n",what,error.message);goto cleanup;}}while(0)
    RUN("GPU resource open",lie_hip_gpu_resources_open(0,NULL,&resources,&error));
    lie_gpu_resource_request stream_request={.kind=LIE_GPU_STREAM,
        .flags=LIE_GPU_RESOURCE_NONBLOCKING,.release_order=100};
    RUN("Stream acquisition",lie_gpu_resources_take(resources,&stream_request,&stream,&error));
    RUN("Stream binding",lie_gpu_resources_bind_stream(resources,stream,&error));
    RUN("Transfer open",lie_hip_gpu_transfers_open(stream,&transfers,&error));
    const lie_matrix_runtime_options matrix_options={
        .abi_version=LIE_MATRIX_RUNTIME_ABI,
        .struct_bytes=sizeof(lie_matrix_runtime_options)};
    RUN("Matrix open",lie_hip_qwen_matrix_open(stream,&matrix_options,&matrix,&error));
    RUN("Graph open",lie_hip_gpu_graphs_open(0,stream,&graphs,&error));
    RUN("Weight allocation",lie_gpu_resources_array(resources,wb,1,10,&dw,NULL,&error));
    RUN("Input allocation",lie_gpu_resources_array(resources,xb,1,10,&dx,NULL,&error));
    RUN("Output allocation",lie_gpu_resources_array(resources,yb,1,10,&dy,NULL,&error));
    RUN("Readback staging",lie_gpu_transfers_stage(transfers,yb,&readback,&error));
    RUN("Weight upload",lie_gpu_transfers_copy(transfers,dw,weights,wb,LIE_GPU_UPLOAD,&error));
    RUN("Weight retirement",lie_gpu_transfers_drain(transfers,&error));
    lie_qwen_dense_request request={LIE_GGUF_F32,K,m,rows,prefill,10240};
    RUN("Shared dense policy",lie_qwen_dense_route_make(&request,&f.route,&error));
    /* Exact retained Executor::DenseBatch rule: rows>8/non-Q8 calls
     * SmallGemm, while rows<=8 calls Dense. It is not a new product policy. */
    if(batch&&rows>8)f.route=LIE_QWEN_DENSE_SMALL;
    if(f.route!=LIE_QWEN_DENSE_SMALL&&f.route!=LIE_QWEN_DENSE_F32_BLAS){
        fputs("Unexpected original-F32 route\n",stderr);goto cleanup;
    }
    RUN("Shared BLAS policy",lie_qwen_blas_plan_make(LIE_GGUF_F32,m,rows,K,&f.plan,&error));
    f.matrix=matrix;f.weights=dw;f.input=dx;f.output=(float*)dy+GUARD;
    f.m=m;f.rows=rows;f.stream=stream;
    for(unsigned epoch=0;epoch<3;++epoch){
        if(!lie_qual_f32_stack_input(input,m,K,rows,epoch))goto cleanup;
        for(size_t i=0;i<yc+2*GUARD;++i)sentinel[i]=canary;
        RUN("Changed input upload",lie_gpu_transfers_copy(transfers,dx,input,xb,LIE_GPU_UPLOAD,&error));
        RUN("Output guards upload",lie_gpu_transfers_copy(transfers,dy,sentinel,yb,LIE_GPU_UPLOAD,&error));
        RUN("Upload retirement",lie_gpu_transfers_drain(transfers,&error));
        /* Eager warmup, capture, then replay with changed input contents and
         * the same borrowed addresses. No host timing is a GPU timing. */
        RUN("Original F32 projection",lie_gpu_graphs_run(graphs,1,true,body,&f,true,&error));
        RUN("Full output readback",lie_gpu_transfers_copy(transfers,readback,dy,yb,LIE_GPU_READBACK,&error));
        RUN("Readback retirement",lie_gpu_transfers_drain(transfers,&error));
        const float *got=readback;bool guards=true;
        for(size_t i=0;i<GUARD;++i)
            if(got[i]!=canary||got[GUARD+yc+i]!=canary)guards=false;
        lie_qual_f32_stack_errors errors={0};
        bool correct=lie_qual_f32_stack_check(weights,input,got+GUARD,m,K,rows,
                                              epoch,reference,&errors);
        bool retained=save_array(argv[5],epoch,"output-with-guards.f32",got,
                                 yc+2*GUARD,sizeof(float)) &&
                      save_array(argv[5],epoch,"reference.f64",reference,yc,sizeof(double));
        printf("{\"epoch\":%u,\"m\":%u,\"k\":%u,\"rows\":%u,\"route\":%u,"
               "\"outputs\":%zu,\"mismatches\":%zu,\"nonfinite\":%zu,"
               "\"exact_basis_checks\":%zu,\"maximum_absolute_error\":%.17g,"
               "\"maximum_bound_ratio\":%.17g,\"guards\":%s,"
               "\"full_arrays_retained\":%s,\"numerics_passed\":%s}\n",
               epoch,m,K,rows,(unsigned)f.route,errors.outputs,errors.mismatches,
               errors.nonfinite,errors.exact_basis_checks,errors.maximum_absolute_error,
               errors.maximum_bound_ratio,guards?"true":"false",retained?"true":"false",
               correct&&guards&&retained?"true":"false");
        fflush(stdout);
        if(!correct||!guards||!retained)goto cleanup;
    }
    lie_gpu_graph_info info={0};
    RUN("Graph inspection",lie_gpu_graphs_inspect(graphs,&info,&error));
    if(f.body_calls!=2||info.executables!=1||info.capture_open){
        fputs("Expected eager/capture/replay route not observed\n",stderr);goto cleanup;
    }
    result=0;
cleanup:
    /* Graph retirement precedes every borrowed buffer/matrix/stream release.
     * A failed drain is not permission to free potentially live consumers. */
    if(graphs&&lie_gpu_graphs_close(&graphs,&error)!=LIE_OK){
        fprintf(stderr,"Graph retirement: %s\n",error.message);return 1;
    }
    if(resources&&lie_gpu_resources_synchronize(resources,&error)!=LIE_OK){
        fprintf(stderr,"Queue retirement: %s\n",error.message);return 1;
    }
    if(transfers&&lie_gpu_transfers_close(&transfers,&error)!=LIE_OK){
        fprintf(stderr,"Transfer retirement: %s\n",error.message);return 1;
    }
    if(matrix&&lie_matrix_runtime_close(&matrix,&error)!=LIE_OK){
        fprintf(stderr,"Matrix retirement: %s\n",error.message);return 1;
    }
    if(resources&&lie_gpu_resources_close(&resources,&error)!=LIE_OK){
        fprintf(stderr,"Resource retirement: %s\n",error.message);return 1;
    }
    free(reference);free(sentinel);free(input);free(weights);
    if(result==0)puts("{\"original_F32_fixture_passed\":true,\"epochs\":3,"
        "\"body_calls\":2,\"model_inference\":false,\"timing_qualified\":false}");
    return result;
#undef RUN
}
