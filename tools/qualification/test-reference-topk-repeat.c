/* SPDX-License-Identifier: MIT */
/* HOST-only mocked lifetime/failure checks. No reference CPU or GPU forward. */
#define main unused_topk_client_main
#include "reference-topk-repeat.c"
#undef main
#include <assert.h>
#include <dirent.h>
static int mode,context_live,buffer_live,pending,executions;
static char context_token,buffer_token,graph_token,backend_token;
static struct ggml_tensor a,b;
static float in[64];static int32_t out[20];
struct ggml_context *ggml_init(struct ggml_init_params p){
    assert(p.no_alloc&&!p.mem_buffer&&p.mem_size>=1024);
    if(mode==1)return NULL;
    context_live=1;return(void*)&context_token;
}
void ggml_free(struct ggml_context *c){assert(c==(void*)&context_token&&!buffer_live&&!pending);context_live=0;}
struct ggml_tensor *ggml_new_tensor_2d(struct ggml_context *c,enum ggml_type t,int64_t n,int64_t r){
    assert(c==(void*)&context_token&&t==GGML_TYPE_F32&&n==16&&r==4);
    return mode==2?NULL:&a;
}
struct ggml_tensor *ggml_top_k(struct ggml_context *c,struct ggml_tensor *v,int k){
    assert(c==(void*)&context_token&&v==&a&&k==5);b.type=GGML_TYPE_I32;return &b;
}
struct ggml_cgraph *ggml_new_graph_custom(struct ggml_context *c,size_t n,bool grads){
    assert(c==(void*)&context_token&&n==32&&!grads);return(void*)&graph_token;
}
bool ggml_is_contiguous(const struct ggml_tensor *t){assert(t==&b);return true;}
bool ggml_backend_supports_op(ggml_backend_t d,const struct ggml_tensor *t){assert(d==(void*)&backend_token&&t==&b);return mode!=3;}
void ggml_build_forward_expand(struct ggml_cgraph *g,struct ggml_tensor *t){assert(g==(void*)&graph_token&&t==&b);}
ggml_backend_buffer_t ggml_backend_alloc_ctx_tensors(struct ggml_context *c,ggml_backend_t d){
    assert(c==(void*)&context_token&&d==(void*)&backend_token);
    if(mode==4)return NULL;
    buffer_live=1;return(void*)&buffer_token;
}
void ggml_backend_buffer_free(ggml_backend_buffer_t v){assert(v==(void*)&buffer_token&&!pending&&context_live);buffer_live=0;}
void ggml_backend_tensor_set(struct ggml_tensor *t,const void *p,size_t off,size_t n){
    assert(buffer_live&&!off);pending=1;
    if(t==&a){assert(n==sizeof(in));memcpy(in,p,n);}else{assert(t==&b&&n==sizeof(out));memcpy(out,p,n);}
}
void ggml_backend_tensor_get(const struct ggml_tensor *t,void *p,size_t off,size_t n){assert(t==&b&&!off&&n==sizeof(out)&&!pending);memcpy(p,out,n);}
void ggml_backend_synchronize(ggml_backend_t d){assert(d==(void*)&backend_token);pending=0;}
enum ggml_status ggml_backend_graph_compute(ggml_backend_t d,struct ggml_cgraph *g){
    assert(d==(void*)&backend_token&&g==(void*)&graph_token&&buffer_live);pending=1;++executions;
    if(mode==5)return GGML_STATUS_FAILED;
    for(int r=0;r<4;++r)for(int j=0;j<5;++j)out[r*5+j]=j;
    return GGML_STATUS_SUCCESS;
}
int main(void){
    assert(gpu_type(GGML_BACKEND_DEVICE_TYPE_GPU)&&gpu_type(GGML_BACKEND_DEVICE_TYPE_IGPU));
    assert(!gpu_type(GGML_BACKEND_DEVICE_TYPE_CPU)&&!gpu_type(GGML_BACKEND_DEVICE_TYPE_ACCEL));
    char path[]="/tmp/lie-topk-host-XXXXXX";assert(mkdtemp(path)&&chdir(path)==0);
    for(mode=0;mode<7;++mode){
        executions=0;
        if(mode==6){FILE *f=fopen("case-0-input.f32","wx");assert(f&&fclose(f)==0);}
        bool ok=one_case((void*)&backend_token,0,shapes[0]);
        assert(ok==(mode==0)&&!context_live&&!buffer_live&&!pending);
        assert(executions==(mode==0?REPEATS:mode==5?1:0));
        DIR *dir=opendir(".");assert(dir);struct dirent *e;
        while((e=readdir(dir)))if(e->d_name[0]!='.')assert(unlink(e->d_name)==0);
        assert(closedir(dir)==0);
    }
    assert(chdir("/")==0&&rmdir(path)==0);
    puts("HOST top-k lifetime: 7 cases PASS; NOT GPU/INFERENCE");return 0;
}
