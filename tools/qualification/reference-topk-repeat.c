/* SPDX-License-Identifier: MIT */
/* Standalone synthetic GPU diagnostic using a pinned, unmodified GGML backend.
 * No model loading, host neural forward, timing or quality claim. */
#define _POSIX_C_SOURCE 200809L
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "reference_cpu_guard.h"
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

enum { CASES=6, REPEATS=16 };
struct shape { unsigned cols, rows, k, pattern; };
static const struct shape shapes[CASES]={
    {16,4,5,0},{31184,32,2051,0},{31184,32,2051,1},
    {31184,32,2051,2},{31184,32,2051,3},{31184,32,2051,4}
};

static bool gpu_type(enum ggml_backend_dev_type type) {
    return type==GGML_BACKEND_DEVICE_TYPE_GPU||type==GGML_BACKEND_DEVICE_TYPE_IGPU;
}

/* Synthetic input construction only. Pattern 2 uses row-local r4 tails and
 * future -infinity masks. Pattern 4 permutes tied cells
 * within narrow spans; it is a distinct layout, not the model's layout. */
static float input_value(struct shape s,unsigned row,unsigned col) {
    if(s.pattern==0)return (float)(s.cols-col);
    if(s.pattern==3)return 0.0f;
    if(s.pattern==4)col=(col%4)*(s.cols/4)+col/4;
    if(s.pattern==2) {
        unsigned tail=row%4,complete=s.cols-4;
        if(col>=complete+tail)return -INFINITY;
        if(col>=complete)return 1.0e9f;
    }
    return (float)(s.cols/4-col/4);
}

static bool write_array(const char *name,const void *p,size_t bytes) {
    FILE *f=fopen(name,"wbx");
    if(!f)return false;
    bool ok=fwrite(p,1,bytes,f)==bytes;
    return fclose(f)==0&&ok;
}

static bool one_case(ggml_backend_t backend,unsigned index,struct shape s) {
    struct ggml_context *ctx=NULL;ggml_backend_buffer_t buffer=NULL;
    float *input=malloc((size_t)s.cols*s.rows*sizeof(float));
    int32_t *output=malloc((size_t)s.k*s.rows*sizeof(int32_t));
    bool ok=false;char path[100];
    if(!input||!output)goto done;
    for(unsigned r=0;r<s.rows;++r)for(unsigned c=0;c<s.cols;++c)
        input[(size_t)r*s.cols+c]=input_value(s,r,c);
    struct ggml_init_params params={.mem_size=1048576,.mem_buffer=NULL,.no_alloc=true};
    ctx=ggml_init(params);if(!ctx)goto done;
    struct ggml_tensor *a=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,s.cols,s.rows);
    if(!a)goto done;
    struct ggml_tensor *b=ggml_top_k(ctx,a,(int)s.k);
    struct ggml_cgraph *graph=ggml_new_graph_custom(ctx,32,false);
    if(!a||!b||!graph||b->type!=GGML_TYPE_I32||!ggml_is_contiguous(b)||
       !ggml_backend_supports_op(backend,b))goto done;
    ggml_build_forward_expand(graph,b);
    buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);if(!buffer)goto done;
    ggml_backend_tensor_set(a,input,0,(size_t)s.cols*s.rows*4);
    snprintf(path,sizeof(path),"case-%u-input.f32",index);
    if(!write_array(path,input,(size_t)s.cols*s.rows*4))goto done;
    for(unsigned repeat=0;repeat<REPEATS;++repeat) {
        for(size_t j=0;j<(size_t)s.k*s.rows;++j)output[j]=-1-(int32_t)repeat;
        ggml_backend_tensor_set(b,output,0,(size_t)s.k*s.rows*4);
        if(ggml_backend_graph_compute(backend,graph)!=GGML_STATUS_SUCCESS)goto done;
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(b,output,0,(size_t)s.k*s.rows*4);
        snprintf(path,sizeof(path),"case-%u-repeat-%u.i32",index,repeat);
        if(!write_array(path,output,(size_t)s.k*s.rows*4))goto done;
    }
    snprintf(path,sizeof(path),"case-%u.json",index);
    FILE *f=fopen(path,"wx");if(!f)goto done;
    int written=fprintf(f,"{\"cols\":%u,\"rows\":%u,\"k\":%u,\"pattern\":%u,\"repeats\":%u}\n",
        s.cols,s.rows,s.k,s.pattern,REPEATS);
    ok=fclose(f)==0&&written>0;
done:
    /* Drain before any tensor, context or host buffer is reclaimed. The
     * backend synchronizer is void and aborts on an underlying HIP failure. */
    ggml_backend_synchronize(backend);
    if(buffer)ggml_backend_buffer_free(buffer);
    if(ctx)ggml_free(ctx);
    free(input);free(output);return ok;
}

int main(int argc,char **argv) {
    umask(0077);
    if(argc==2&&!strcmp(argv[1],"--build-info")) {
        puts("{\"kind\":\"synthetic-reference-topk\",\"GPU_used\":false,\"model_inference\":false,\"cases\":6,\"repeats\":16}");
        return 0;
    }
    if(argc!=4||strcmp(argv[1],"--run"))return 2;
    if(mkdir(argv[3],0700)||chdir(argv[3]))return 2;
    /* This saved HIP backend is linked-component style, not a GGML dynamic
     * plugin: its public entry is ggml_backend_cuda_reg (ggml-cuda.h).
     * Resolve the exact supplied library; never search or fall back to CPU. */
    void *library=dlopen(argv[2],RTLD_NOW|RTLD_LOCAL);
    if(!library){fputs("Backend library load failed\n",stderr);return 1;}
    void *symbol=dlsym(library,"ggml_backend_cuda_reg");
    ggml_backend_reg_t (*get_registry)(void)=NULL;
    _Static_assert(sizeof(get_registry)==sizeof(symbol),"POSIX function pointer ABI");
    if(!symbol){fputs("Linked backend entry missing\n",stderr);return 1;}
    memcpy(&get_registry,&symbol,sizeof(get_registry));
    ggml_backend_reg_t reg=get_registry();
    if(!reg||!lie_reference_cpu_guard_install()){fputs("Backend registry or CPU guard unavailable\n",stderr);return 1;}
    ggml_backend_dev_t device=NULL;
    for(size_t i=0;i<ggml_backend_reg_dev_count(reg);++i) {
        ggml_backend_dev_t d=ggml_backend_reg_dev_get(reg,i);
        if(gpu_type(ggml_backend_dev_type(d))) {
            if(device){fputs("Multiple GPU devices\n",stderr);return 1;}
            device=d;
        }
    }
    ggml_backend_t backend=device?ggml_backend_dev_init(device,NULL):NULL;
    if(!backend){fputs("GPU backend unavailable\n",stderr);return 1;}
    fprintf(stderr,"Pinned backend device type: %d\n",(int)ggml_backend_dev_type(device));
    /* Allows the external owner to observe this short process's mappings. */
    sleep(1);
    bool ok=true;
    for(unsigned i=0;i<CASES&&ok;++i) {
        ok=one_case(backend,i,shapes[i]);
        if(!ok)fprintf(stderr,"Synthetic case failed: %u\n",i);
    }
    ggml_backend_synchronize(backend);ggml_backend_free(backend);
    struct lie_reference_cpu_guard_counts c=lie_reference_cpu_guard_counts();
    ok=ok&&lie_reference_cpu_guard_intact()&&!c.backends_created&&
        !c.direct_graphs_refused&&!c.planned_graphs_refused;
    /* Registry stays loaded until process exit: the guard holds its CPU
     * device interface; no late backend registration or unloading is allowed. */
    if(!ok)return 1;
    puts("{\"completed_cases\":6,\"CPU_graphs\":0,\"model_inference\":false,\"performance_claim\":false}");
    return 0;
}
