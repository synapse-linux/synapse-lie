/* SPDX-License-Identifier: MIT */
/* HOST-only transport/lifetime contract; no CPU model or GPU computation. */
#define _GNU_SOURCE
#define dlsym lie_test_dlsym
#include "reference_topk_wrap.c"
#undef dlsym
#include <assert.h>
#include <dirent.h>

static float scores_data[48];static int32_t ids_data[48];
static struct ggml_tensor input,output;
static char device_buffer;
static unsigned drains,copies,emits,original_calls;
static unsigned fail_drain,fail_copy;static bool fail_emit,host_buffer;
static size_t override_bytes;
size_t ggml_nbytes(const struct ggml_tensor *t){return override_bytes?override_bytes:t->nb[1]*((size_t)t->ne[1]-1)+(size_t)t->ne[0]*4;}
bool ggml_backend_buffer_is_host(ggml_backend_buffer_t b){assert(b==(void*)&device_buffer);return host_buffer;}
uint32_t hipDeviceSynchronize(void){++drains;return fail_drain==drains?1:0;}
uint32_t hipMemcpyDtoHAsync(void *to,void *from,size_t bytes,void *stream){
    assert(!stream);++copies;memcpy(to,from,bytes);return fail_copy==copies?1:0;
}
static void original_topk(void *ctx,struct ggml_tensor *dst){
    assert(ctx==&device_buffer&&dst==&output);++original_calls;
    for(unsigned i=0;i<48;++i)ids_data[i]=(int32_t)(i%16);
}
void *lie_test_dlsym(void *handle,const char *name){
    assert(handle==RTLD_NEXT&&!strcmp(name,TOPK_SYMBOL));
    void (*f)(void *,struct ggml_tensor *)=original_topk;void *p=NULL;memcpy(&p,&f,sizeof(p));return p;
}
static bool check_emit(void *unused,const lie_qual_topk_row *r,const float *s,const int32_t *i){
    (void)unused;++emits;assert(r->layer==3&&r->cols==16&&r->rows==3&&r->k==16);
    assert(r->score_offset==128&&r->id_offset==128);
    assert(!memcmp(s,scores_data+32,64)&&!memcmp(i,ids_data+32,64));
    return !fail_emit;
}
static void tensors(void){
    drains=copies=emits=original_calls=0;fail_drain=fail_copy=0;fail_emit=host_buffer=false;override_bytes=0;
    input=(struct ggml_tensor){.type=GGML_TYPE_F32,.buffer=(void*)&device_buffer,
        .ne={16,3,1,1},.nb={4,64,192,192},.data=scores_data};
    strcpy(input.name,"indexer_score_tokens-3");
    output=(struct ggml_tensor){.type=GGML_TYPE_I32,.buffer=(void*)&device_buffer,
        .ne={16,3,1,1},.nb={4,64,192,192},.data=ids_data,.op=GGML_OP_TOP_K,.src={&input}};
    for(unsigned i=0;i<48;++i){scores_data[i]=(float)i;ids_data[i]=(int32_t)(i%16);}
}
int main(void){
    lie_qual_topk_rows_ops ops={.is_host=host,.drain=drain,.copy=copy,.emit=check_emit};
    unsigned cases=0;
    for(unsigned mode=0;mode<22;++mode){
        tensors();lie_qual_topk_rows s={0};assert(lie_qual_topk_rows_init(&s,&ops));
        switch(mode){
        case 1:strcpy(input.name,"ffn_gate-3");break;
        case 2:strcpy(input.name,"indexer_score_tokens-03");break;
        case 3:strcpy(input.name,"indexer_score_tokens-48");break;
        case 4:strcpy(input.name,"indexer_score_tokens-4");break;
        case 5:strcpy(input.name,"indexer_score_tokens-");break;
        case 6:input.ne[0]=32769;break;
        case 7:input.ne[1]=0;break;
        case 8:host_buffer=true;break;
        case 9:input.buffer=NULL;break;
        case 10:input.nb[1]=SIZE_MAX;break;
        case 11:input.data=(void*)(UINTPTR_MAX-10);break;
        case 12:override_bytes=150;break;
        case 13:fail_drain=1;break;
        case 14:fail_drain=2;break;
        case 15:fail_copy=1;break;
        case 16:fail_copy=2;break;
        case 17:fail_emit=true;break;
        case 18:output.ne[0]=15;break;
        case 19:s.records=192;break;
        case 20:input.ne[2]=2;break;
        case 21:memset(input.name,'x',sizeof(input.name));break;
        }
        bool ok=lie_qual_topk_rows_observe(&s,&output);assert(ok==(mode<=1));
        assert(s.records==(mode==0?1:mode==19?192:0));
        if(mode==1)assert(!drains&&!copies&&!emits);
        if(mode==14){assert(s.pending&&!lie_qual_topk_rows_close(&s));fail_drain=0;assert(lie_qual_topk_rows_retire(&s));}
        assert(!s.pending&&lie_qual_topk_rows_close(&s));++cases;
    }
    /* Real wrapper forwarding and filesystem transport with mocked HIP. */
    tensors();char dir[]="/tmp/lie-topk-capture-XXXXXX";assert(mkdtemp(dir));
    assert(setenv("LIE_QUAL_TOPK_ROWS_DIR",dir,1)==0);
    for(unsigned i=0;i<3;++i)lie_qual_topk_entry(&device_buffer,&output);
    assert(original_calls==3&&state.records==3&&!state.failed&&copies==6);
    finish();assert(directory==-1&&!state.scores);
    char path[512];snprintf(path,sizeof(path),"%s/row-002-ids.i32",dir);
    FILE *f=fopen(path,"rb");assert(f);int32_t got[16];assert(fread(got,4,16,f)==16&&fclose(f)==0);
    assert(!memcmp(got,ids_data+32,64));
    DIR *d=opendir(dir);assert(d);struct dirent *e;
    while((e=readdir(d)))if(e->d_name[0]!='.'){
        snprintf(path,sizeof(path),"%s/%s",dir,e->d_name);assert(unlink(path)==0);
    }
    assert(closedir(d)==0&&rmdir(dir)==0);
    printf("HOST top-k observer: %u shape/lifetime cases and forwarding transport PASS; NOT GPU/INFERENCE\n",cases);
    return 0;
}
