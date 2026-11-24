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
enum { MAX_SAVED_ROWS=8, MAX_SAVED_COLS=32768 };
struct saved_row { struct shape shape; float *scores; };
struct saved_rows { unsigned count; struct saved_row row[MAX_SAVED_ROWS]; };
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

static void free_saved(struct saved_rows *p) {
    for(unsigned i=0;i<MAX_SAVED_ROWS;++i)free(p->row[i].scores);
    *p=(struct saved_rows){0};
}

/* Private little-endian packet: TKR1, u32 count, then count repetitions of
 * u32 columns, u32 k and columns raw F32 scores. No model arithmetic here. */
static bool read_saved(const char *path,struct saved_rows *p) {
    const uint32_t endian=1;
    if(*(const unsigned char *)&endian!=1||p->count)return false;
    FILE *f=fopen(path,"rb");if(!f)return false;
    uint32_t magic=0,count=0;bool ok=false;
    if(fread(&magic,4,1,f)!=1||magic!=UINT32_C(0x31524b54)||
       fread(&count,4,1,f)!=1||!count||count>MAX_SAVED_ROWS)goto done;
    for(unsigned i=0;i<count;++i) {
        uint32_t n=0,k=0;
        if(fread(&n,4,1,f)!=1||fread(&k,4,1,f)!=1||!n||n>MAX_SAVED_COLS||!k||k>n||k>2051)goto done;
        p->row[i].scores=malloc((size_t)n*4);if(!p->row[i].scores)goto done;
        if(fread(p->row[i].scores,4,n,f)!=n)goto done;
        unsigned finite=0;
        for(unsigned j=0;j<n;++j) {
            float x=p->row[i].scores[j];
            if(isfinite(x))++finite;else if(x!=-INFINITY)goto done;
        }
        if(finite<k)goto done;
        p->row[i].shape=(struct shape){n,32,k,5};
    }
    if(fgetc(f)!=EOF||ferror(f))goto done;
    p->count=count;ok=true;
done:
    if(fclose(f))ok=false;
    if(!ok)free_saved(p);
    return ok;
}

static bool one_input(ggml_backend_t backend,unsigned index,struct shape s,const float *saved) {
    struct ggml_context *ctx=NULL;ggml_backend_buffer_t buffer=NULL;
    float *input=malloc((size_t)s.cols*s.rows*sizeof(float));
    int32_t *output=malloc((size_t)s.k*s.rows*sizeof(int32_t));
    bool ok=false;char path[100];
    if(!input||!output)goto done;
    for(unsigned r=0;r<s.rows;++r)for(unsigned c=0;c<s.cols;++c)
        input[(size_t)r*s.cols+c]=saved?saved[c]:input_value(s,r,c);
    struct ggml_init_params params={.mem_size=1048576,.mem_buffer=NULL,.no_alloc=true};
    ctx=ggml_init(params);if(!ctx)goto done;
    struct ggml_tensor *a=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,s.cols,s.rows);
    if(!a)goto done;
#ifdef LIE_QUAL_TOPK_OBSERVER_FIXTURE
    if(s.cols>1024)ggml_set_name(a,"indexer_score_tokens-3");
#endif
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

static bool one_case(ggml_backend_t backend,unsigned index,struct shape s) {
    return one_input(backend,index,s,NULL);
}

static int run_client(const char *backend_path,const char *directory,const struct saved_rows *saved) {
    if(mkdir(directory,0700)||chdir(directory))return 2;
    /* This saved HIP backend is linked-component style, not a GGML dynamic
     * plugin: its public entry is ggml_backend_cuda_reg (ggml-cuda.h).
     * Resolve the exact supplied library; never search or fall back to CPU. */
    /* The observer fixture needs its original entry in RTLD_NEXT's scope.
     * Ordinary repeatability qualification retains the local registry load. */
#ifdef LIE_QUAL_TOPK_OBSERVER_FIXTURE
    void *library=dlopen(backend_path,RTLD_NOW|RTLD_GLOBAL);
#else
    void *library=dlopen(backend_path,RTLD_NOW|RTLD_LOCAL);
#endif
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
    unsigned count=saved->count?saved->count:CASES;
    for(unsigned i=0;i<count&&ok;++i) {
        ok=saved->count?one_input(backend,i,saved->row[i].shape,saved->row[i].scores):one_case(backend,i,shapes[i]);
        if(!ok)fprintf(stderr,"Synthetic case failed: %u\n",i);
    }
    ggml_backend_synchronize(backend);ggml_backend_free(backend);
    struct lie_reference_cpu_guard_counts c=lie_reference_cpu_guard_counts();
    ok=ok&&lie_reference_cpu_guard_intact()&&!c.backends_created&&
        !c.direct_graphs_refused&&!c.planned_graphs_refused;
    /* Registry stays loaded until process exit: the guard holds its CPU
     * device interface; no late backend registration or unloading is allowed. */
    if(!ok)return 1;
    printf("{\"completed_cases\":%u,\"CPU_graphs\":0,\"model_inference\":false,\"performance_claim\":false}\n",count);
    return 0;
}

int main(int argc,char **argv) {
    umask(0077);
    if(argc==2&&!strcmp(argv[1],"--build-info")) {
        puts("{\"kind\":\"synthetic-reference-topk\",\"GPU_used\":false,\"model_inference\":false,\"cases\":6,\"repeats\":16,\"saved_rows_supported\":true}");return 0;
    }
    if(argc==3&&!strcmp(argv[1],"--check-rows")) {
        struct saved_rows p={0};bool ok=read_saved(argv[2],&p);unsigned n=p.count;free_saved(&p);
        if(ok)printf("{\"validated_rows\":%u,\"GPU_used\":false}\n",n);
        return ok?0:2;
    }
    struct saved_rows p={0};int code=2;
    if(argc==4&&!strcmp(argv[1],"--run"))code=run_client(argv[2],argv[3],&p);
    else if(argc==5&&!strcmp(argv[1],"--replay")&&read_saved(argv[3],&p))code=run_client(argv[2],argv[4],&p);
    free_saved(&p);return code;
}
