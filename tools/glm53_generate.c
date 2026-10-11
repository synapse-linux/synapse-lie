/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
#include "lie/glm53_session.h"
#include "lie/glm53_tokenizer.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double now(void) {struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec/1e9;}
static int number(const char *p,unsigned *out) {
    char *end=NULL;errno=0;unsigned long n=strtoul(p,&end,10);
    if(errno || !*p || *end || n>1048576 || !n)return 0;
    *out=(unsigned)n;return 1;
}
static lie_status append(const lie_glm53_tokenizer *tok,const char *text,int special,int32_t *ids,size_t capacity,size_t *used,lie_error *e) {
    size_t n=0;lie_status s=lie_glm53_tokenize(tok,text,strlen(text),special,ids+*used,capacity-*used,&n,e);
    if(s==LIE_OK)*used+=n;
    return s;
}
int main(int argc,char **argv) {
#if LIE_GLM53_QWEN_PROJECTIONS_PREFILL && LIE_GLM53_QWEN_PROJECTIONS_DECODE
    fprintf(stderr,"GLM numerical path: Qwen Q8_1 projection candidate for prefill and decode (unqualified model quality)\n");
#elif LIE_GLM53_QWEN_PROJECTIONS_PREFILL
    fprintf(stderr,"GLM numerical path: Qwen Q8_1 projection candidate for prefill only (unqualified model quality)\n");
#elif LIE_GLM53_QWEN_PROJECTIONS_DECODE
    fprintf(stderr,"GLM numerical path: Qwen Q8_1 projection candidate for decode only (unqualified model quality)\n");
#endif
#if LIE_GLM53_GPU_SCOPES_PREFILL && LIE_GLM53_GPU_SCOPES_DECODE
    fprintf(stderr,"GLM submission scopes: prefill and decode candidates (unqualified GPU/model/performance)\n");
#elif LIE_GLM53_GPU_SCOPES_PREFILL
    fprintf(stderr,"GLM submission scopes: prefill candidate only (unqualified GPU/model/performance)\n");
#elif LIE_GLM53_GPU_SCOPES_DECODE
    fprintf(stderr,"GLM submission scopes: decode candidate only (unqualified GPU/model/performance)\n");
#endif
    const char *path=NULL,*prompt=NULL;unsigned context=256,maximum=96;int rendered=0;
    for(int i=1;i<argc;++i) {
        if(i+1>=argc){fprintf(stderr,"Missing option value\n");return 1;}
        if(!strcmp(argv[i],"--model"))path=argv[++i];
        else if(!strcmp(argv[i],"--prompt")){prompt=argv[++i];rendered=0;}
        else if(!strcmp(argv[i],"--rendered")){prompt=argv[++i];rendered=1;}
        else if(!strcmp(argv[i],"--context")){if(!number(argv[++i],&context))return 1;}
        else if(!strcmp(argv[i],"--max-new-tokens")){if(!number(argv[++i],&maximum))return 1;}
        else {fprintf(stderr,"Unknown option: %s\n",argv[i]);return 1;}
    }
    if(!path || !prompt){fprintf(stderr,"Usage: synapse-lie-glm53 --model GGUF (--prompt TEXT | --rendered TEXT) [--context N] [--max-new-tokens N]\n");return 1;}
    lie_error error={{0}};lie_gguf_catalog *catalog=NULL;lie_glm53_model *model=NULL;lie_glm53_tokenizer *tok=NULL;lie_glm53_session *session=NULL;
    int32_t *ids=malloc(context*sizeof(*ids));float *logits=malloc(154880*4);size_t count=0;unsigned generated=0;int stopped=0;double load_start=now(),load=0,pp_start=0,pp=0,tg_start=0,tg=0;
    lie_status s=ids && logits?lie_gguf_catalog_open(path,&catalog,&error):LIE_RESOURCE_LIMIT;
    if(s==LIE_OK)s=lie_glm53_tokenizer_open(catalog,&tok,&error);
    if(s==LIE_OK)s=lie_glm53_model_admit(&catalog,&model,&error);
    /* Single-user text rendering exactly follows this model's template, Low
     * reasoning effort, no tools/system overrides. User markers stay ordinary. */
    if(s==LIE_OK && !rendered)s=append(tok,"[gMASK]<sop><|system|>Reasoning Effort: Low<|user|>",1,ids,context,&count,&error);
    if(s==LIE_OK)s=append(tok,prompt,rendered,ids,context,&count,&error);
    if(s==LIE_OK && !rendered)s=append(tok,"<|assistant|><think>",1,ids,context,&count,&error);
    if(s==LIE_OK && (!count || maximum>context-count)){snprintf(error.message,sizeof(error.message),"Prompt plus generation exceeds context");s=LIE_RESOURCE_LIMIT;}
    if(s==LIE_OK){fprintf(stderr,"Opening GLM session: %zu prompt tokens, context %u\n",count,context);fflush(stderr);s=lie_glm53_session_open(model,context,&session,&error);load=now()-load_start;}
    if(s==LIE_OK){fprintf(stderr,"GLM session loaded in %.3f seconds\n",load);fflush(stderr);pp_start=now();}
    if(s==LIE_OK)s=lie_glm53_session_prefill(session,ids,count,logits,154880,&error);
    pp=pp_start?now()-pp_start:0;tg_start=now();
    for(unsigned i=0;s==LIE_OK && i<maximum;++i) {
        int32_t best=0;for(int32_t j=1;j<154880;++j)if(logits[j]>logits[best])best=j;
        if(lie_glm53_is_stop(model,(uint32_t)best)){stopped=1;break;}
        size_t bytes=0;s=lie_glm53_token_bytes(tok,best,NULL,0,&bytes,&error);
        if(s!=LIE_BUFFER_SMALL && s!=LIE_OK)break;
        unsigned char *text=malloc(bytes?bytes:1);if(!text){s=LIE_RESOURCE_LIMIT;break;}
        s=lie_glm53_token_bytes(tok,best,text,bytes,&bytes,&error);
        if(s==LIE_OK && fwrite(text,1,bytes,stdout)!=bytes)s=LIE_BACKEND_FAILED;
        free(text);fflush(stdout);if(s!=LIE_OK)break;++generated;
        if(i+1<maximum)s=lie_glm53_session_step_phase(session,LIE_GLM53_DECODE,best,logits,154880,&error);
    }
    tg=now()-tg_start;uint32_t position=lie_glm53_session_position(session);
    lie_status close_status=lie_glm53_session_close(&session,s==LIE_OK?&error:NULL);if(s==LIE_OK)s=close_status;
    if(s!=LIE_OK)fprintf(stderr,"GLM generation failed: %s (status %d)\n",error.message,(int)s);
    fprintf(stderr,"\n{\"status\":%d,\"prompt_tokens\":%zu,\"generated_tokens\":%u,\"position\":%u,\"stop\":%s,\"load_seconds\":%.6f,\"prefill_seconds\":%.6f,\"decode_seconds\":%.6f,\"sampling\":\"greedy\",\"model_forward\":%s,\"performance_qualification\":false}\n",(int)s,count,generated,position,stopped?"true":"false",load,pp,tg,position?"true":"false");
    free(ids);free(logits);lie_glm53_tokenizer_close(&tok);lie_glm53_model_close(&model);lie_gguf_catalog_close(&catalog);return (int)s;
}
