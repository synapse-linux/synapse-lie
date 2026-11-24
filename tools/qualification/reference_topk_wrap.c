/* SPDX-License-Identifier: MIT */
/* Private C17 observer of a pinned C++ numerical entry. The x86-64 SysV ABI
 * passes the context reference and tensor pointer as two pointers. Its actual
 * PLT relocation and source prototype are required qualification inputs. */
#define _GNU_SOURCE
#include "reference_topk_rows.h"
#include <dlfcn.h>
#include <fcntl.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define TOPK_SYMBOL "_Z18ggml_cuda_op_top_kR25ggml_backend_cuda_contextP11ggml_tensor"
extern uint32_t hipDeviceSynchronize(void);
extern uint32_t hipMemcpyDtoHAsync(void *,void *,size_t,void *);
_Static_assert(sizeof(void *)==8&&sizeof(size_t)==8&&sizeof(int)==4,"Qualified Linux LP64 ABI");
static lie_qual_topk_rows state;
static int directory=-1;
static atomic_flag busy=ATOMIC_FLAG_INIT;
static atomic_bool failed;
static bool configured;

static int drain(void *unused){(void)unused;return (int)hipDeviceSynchronize();}
static int copy(void *unused,void *to,const void *from,size_t bytes){
    (void)unused;return (int)hipMemcpyDtoHAsync(to,(void *)from,bytes,NULL);
}
static bool host(void *unused,ggml_backend_buffer_t buffer){(void)unused;return ggml_backend_buffer_is_host(buffer);}
static bool write_bytes(const char *name,const void *data,size_t bytes){
    int fd=openat(directory,name,O_WRONLY|O_CREAT|O_EXCL|O_CLOEXEC|O_NOFOLLOW,0600);
    if(fd<0)return false;
    FILE *f=fdopen(fd,"wb");if(!f){close(fd);return false;}
    bool ok=fwrite(data,1,bytes,f)==bytes;return fclose(f)==0&&ok;
}
static bool emit(void *unused,const lie_qual_topk_row *r,const float *s,const int32_t *i){
    (void)unused;char name[64],json[256];
    snprintf(name,sizeof(name),"row-%03u-scores.f32",r->ordinal);
    if(!write_bytes(name,s,(size_t)r->cols*4))return false;
    snprintf(name,sizeof(name),"row-%03u-ids.i32",r->ordinal);
    if(!write_bytes(name,i,(size_t)r->k*4))return false;
    int n=snprintf(json,sizeof(json),"{\"ordinal\":%u,\"layer\":%u,\"cols\":%u,\"rows\":%u,\"k\":%u,\"score_offset\":%zu,\"id_offset\":%zu}\n",
        r->ordinal,r->layer,r->cols,r->rows,r->k,r->score_offset,r->id_offset);
    snprintf(name,sizeof(name),"row-%03u.json",r->ordinal);
    return n>0&&(size_t)n<sizeof(json)&&write_bytes(name,json,(size_t)n);
}
static void finish(void){
    if(directory<0)return;
    bool retired=state.scores?lie_qual_topk_rows_retire(&state):true;
    bool ok=retired&&state.scores&&!state.failed&&!atomic_load(&failed)&&state.records>0;
    char json[160];int n=snprintf(json,sizeof(json),"{\"passed\":%s,\"records\":%u,\"pending\":%s,\"graph_callback_installed\":false,\"original_outputs_written\":false}\n",
        ok?"true":"false",state.records,state.pending?"true":"false");
    if(n<=0||(size_t)n>=sizeof(json)||!write_bytes("observer.json",json,(size_t)n))
        fputs("Top-k observer final receipt failed\n",stderr);
    if(retired)(void)lie_qual_topk_rows_close(&state);
    close(directory);directory=-1;
}
static bool setup(void){
    if(configured)return directory>=0&&state.scores;
    configured=true;
    const char *path=getenv("LIE_QUAL_TOPK_ROWS_DIR");
    if(!path||!*path)return false;
    directory=open(path,O_RDONLY|O_DIRECTORY|O_CLOEXEC|O_NOFOLLOW);
    if(directory<0){atomic_store(&failed,true);return false;}
    if(atexit(finish)){atomic_store(&failed,true);return false;}
    lie_qual_topk_rows_ops ops={.is_host=host,.drain=drain,.copy=copy,.emit=emit};
    if(!lie_qual_topk_rows_init(&state,&ops)){atomic_store(&failed,true);return false;}
    return true;
}

void lie_qual_topk_entry(void *,struct ggml_tensor *) __asm__(TOPK_SYMBOL);
void lie_qual_topk_entry(void *context,struct ggml_tensor *dst){
    void *symbol=dlsym(RTLD_NEXT,TOPK_SYMBOL);
    void (*original)(void *,struct ggml_tensor *)=NULL;
    _Static_assert(sizeof(symbol)==sizeof(original),"POSIX function pointer ABI");
    memcpy(&original,&symbol,sizeof(original));
    if(!original){fputs("Original top-k entry missing\n",stderr);_exit(84);}
    original(context,dst);
    if(atomic_flag_test_and_set(&busy)){atomic_store(&failed,true);return;}
    if(setup()&&!lie_qual_topk_rows_observe(&state,dst))atomic_store(&failed,true);
    atomic_flag_clear(&busy);
}
