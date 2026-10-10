/* SPDX-License-Identifier: MIT */
/* Original metadata/image admission only. No inference arithmetic or JIT. */
#define _POSIX_C_SOURCE 200809L
#include "lie/original_artifacts.h"
#include "artifact_sha256.h"
#include "model_json.h"
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#define MIB UINT64_C(1048576)
#define PARSE_RESERVE (2*MIB)
#define PIN "17c73e189f5e6a5304cda7ea37f086f9c49b4788"
#define RECIPE "4c0dea8ebe93a1d445d6a716b5a38995ff6e9362"
#define TORCH "9186a08b2c12b534aa935ca92e3f94834939c06a"
struct lie_original_artifacts {
    pthread_t creator;
    uint32_t failed;
    uint64_t budget,bytes;
    lie_original_artifacts_view view;
    lie_cuda_logprob_lse_bundle bundle;
};
static lie_status fail(lie_error *e,lie_status r,const char *text) {if(e)snprintf(e->message,sizeof(e->message),"%s",text);return r;}
static const mj_value *member(mj_document *d,const mj_value *o,const char *key) {return mj_member(d,o,key);}
static int equal(const mj_value *v,const char *s) {return v && v->kind==MJ_STRING && !strcmp(v->text,s);}
static int uint_value(const mj_value *v,uint32_t *out) {
    if(!v || v->kind!=MJ_NUMBER || !v->is_uint || v->integer>UINT32_MAX)return 0;
    *out=(uint32_t)v->integer;return 1;
}
static int boolean(const mj_value *v,uint32_t *out) {
    if(!v || v->kind!=MJ_BOOL)return 0;
    *out=(uint32_t)v->integer;return 1;
}
static int digest_value(const mj_value *v) {return v && v->kind==MJ_STRING && strlen(v->text)==64 && strspn(v->text,"0123456789abcdef")==64;}
static int zero_option(const mj_value *v) {
    return !v || (v->kind==MJ_BOOL && !v->integer) || (v->kind==MJ_NUMBER && v->is_uint && !v->integer);
}
static int digest_match(const void *data,size_t bytes,const mj_value *v) {
    if(!digest_value(v))return 0;
    lie_artifact_sha256 state;char actual[65];lie_artifact_sha256_init(&state);
    lie_artifact_sha256_update(&state,data,bytes);lie_artifact_sha256_finish(&state,actual);return !strcmp(actual,v->text);
}
static lie_status read_file(lie_original_artifacts *p,int dir,const char *name,uint64_t maximum,char **out,size_t *bytes,lie_error *e) {
    int fd=openat(dir,name,O_RDONLY|O_CLOEXEC|O_NONBLOCK);if(fd<0)return fail(e,LIE_INVALID,"Original artifact file is unavailable");
    struct stat before;lie_status r=LIE_OK;char *data=NULL;
    if(fstat(fd,&before) || !S_ISREG(before.st_mode) || before.st_size<=0 || (uint64_t)before.st_size>maximum ||
       (uint64_t)before.st_size>=SIZE_MAX) {r=fail(e,LIE_INVALID,"Original artifact is not a bounded regular file");goto done;}
    size_t n=(size_t)before.st_size;
    if(n+1>p->budget-p->bytes) {r=fail(e,LIE_RESOURCE_LIMIT,"Original artifacts exceed admitted HOST budget");goto done;}
    data=malloc(n+1);if(!data) {r=LIE_RESOURCE_LIMIT;goto done;}
    size_t at=0;while(at<n) {ssize_t got=read(fd,data+at,n-at);if(got<0 && errno==EINTR)continue;
        if(got<=0) {r=fail(e,LIE_INVALID,"Original artifact changed or could not be read");goto done;}at+=(size_t)got;}
    char extra;ssize_t tail;do {tail=read(fd,&extra,1);} while(tail<0 && errno==EINTR);
    struct stat after;if(tail!=0 || fstat(fd,&after) || before.st_size!=after.st_size ||
       before.st_mtim.tv_sec!=after.st_mtim.tv_sec || before.st_mtim.tv_nsec!=after.st_mtim.tv_nsec ||
       before.st_ctim.tv_sec!=after.st_ctim.tv_sec || before.st_ctim.tv_nsec!=after.st_ctim.tv_nsec) {
        r=fail(e,LIE_INVALID,"Original artifact changed during admission");goto done;
    }
    data[n]=0;
done:
    if(close(fd) && r==LIE_OK)r=fail(e,LIE_BACKEND_FAILED,"Cannot close original artifact input");
    if(r!=LIE_OK) {free(data);return r;}*out=data;*bytes=(size_t)before.st_size;p->bytes+=*bytes+1;return LIE_OK;
}
static lie_status read_json(lie_original_artifacts *p,int dir,const char *name,mj_document *d,char **text,size_t *bytes,uint32_t *reserved,lie_error *e) {
    if(PARSE_RESERVE>p->budget-p->bytes)return fail(e,LIE_RESOURCE_LIMIT,"Original artifact parser reserve exceeds budget");
    p->bytes+=PARSE_RESERVE;*reserved=1;lie_status r=read_file(p,dir,name,MIB,text,bytes,e);
    if(r==LIE_OK)r=mj_parse(*text,*bytes,d,e);
    return r;
}
static void release_json(lie_original_artifacts *p,mj_document *d,char *text,size_t bytes,uint32_t reserved) {
    mj_close(d);if(text) {p->bytes-=bytes+1;free(text);}if(reserved)p->bytes-=PARSE_RESERVE;
}
static lie_status metadata_digest(int dir,const char *name,const mj_value *expected,lie_error *e) {
    int fd=openat(dir,name,O_RDONLY|O_CLOEXEC|O_NONBLOCK);
    if(fd<0)return !expected && errno==ENOENT?LIE_OK:fail(e,LIE_INVALID,"Original tokenizer/template metadata is unavailable");
    struct stat st;lie_status r=LIE_OK;
    if(!expected || !digest_value(expected) || fstat(fd,&st) || !S_ISREG(st.st_mode) || st.st_size<0 || (uint64_t)st.st_size>64*MIB) {
        r=fail(e,LIE_INVALID,"Original tokenizer/template metadata differs from artifact");goto done;
    }
    lie_artifact_sha256 state;lie_artifact_sha256_init(&state);unsigned char buffer[4096];uint64_t count=0;
    for(;;) {ssize_t got=read(fd,buffer,sizeof(buffer));if(got<0 && errno==EINTR)continue;
        if(got<0) {r=LIE_BACKEND_FAILED;goto done;}if(!got)break;count+=(uint64_t)got;
        if(count>64*MIB) {r=LIE_RESOURCE_LIMIT;goto done;}lie_artifact_sha256_update(&state,buffer,(size_t)got);}
    char actual[65];lie_artifact_sha256_finish(&state,actual);
    if(count!=(uint64_t)st.st_size || strcmp(actual,expected->text))r=fail(e,LIE_INVALID,"Original tokenizer/template digest mismatch");
done:if(close(fd) && r==LIE_OK)r=LIE_BACKEND_FAILED;return r;
}
static lie_status ids(lie_original_artifacts *p,mj_document *d,const mj_value *v,uint32_t maximum,uint32_t vocabulary,
    const int32_t **out,uint32_t *count,lie_error *e) {
    if(!v || v->kind!=MJ_ARRAY || v->count>maximum)return fail(e,LIE_INVALID,"Invalid original marker sequence");
    if(!v->count)return LIE_OK;
    uint64_t bytes=(uint64_t)v->count*4;
    if(bytes>p->budget-p->bytes)return LIE_RESOURCE_LIMIT;
    int32_t *values=malloc((size_t)bytes);if(!values)return LIE_RESOURCE_LIMIT;
    for(uint32_t i=0;i<v->count;++i) {uint32_t n;if(!uint_value(mj_at(d,v,i),&n) || n>=vocabulary || n>INT32_MAX) {
            free(values);return fail(e,LIE_INVALID,"Original marker exceeds physical vocabulary");}values[i]=(int32_t)n;}
    *out=values;*count=v->count;p->bytes+=bytes;return LIE_OK;
}
static lie_status markers(lie_original_artifacts *p,int dir,int model,const lie_original_artifacts_options *o,lie_error *e) {
    mj_document d={0};char *text=NULL;size_t bytes=0;uint32_t reserved=0;
    lie_status r=read_json(p,dir,"markers.json",&d,&text,&bytes,&reserved,e);if(r!=LIE_OK)goto done;
    const mj_value *root=d.values,*metadata=member(&d,root,"token_metadata_sha256"),*versions=member(&d,root,"sdk_versions");uint32_t vocab,available,cuda,weights;
    if(!equal(member(&d,root,"source_pin"),PIN) || !equal(member(&d,root,"recipe_pin"),RECIPE) ||
       !uint_value(member(&d,root,"physical_vocabulary"),&vocab) || vocab!=o->vocabulary ||
       !boolean(member(&d,root,"available"),&available) || !boolean(member(&d,root,"cuda_initialized"),&cuda) || cuda ||
       !boolean(member(&d,root,"weights_read"),&weights) || weights || !metadata || metadata->kind!=MJ_OBJECT ||
       !equal(member(&d,versions,"tokenizers"),"0.23.1") || !equal(member(&d,versions,"numpy"),"2.1.0")) {
        r=fail(e,LIE_INVALID,"Original marker provenance differs from frozen input");goto done;
    }
    const char *names[]={"config.json","tokenizer.json","tokenizer_config.json","chat_template.jinja"};
    for(unsigned i=0;i<4;++i) {r=metadata_digest(model,names[i],member(&d,metadata,names[i]),e);if(r!=LIE_OK)goto done;}
    r=ids(p,&d,member(&d,root,"openers"),o->vocabulary,o->vocabulary,&p->view.openers,&p->view.opener_count,e);if(r!=LIE_OK)goto done;
    r=ids(p,&d,member(&d,root,"assistant"),2048,o->vocabulary,&p->view.assistant,&p->view.assistant_count,e);if(r!=LIE_OK)goto done;
    if(available!=(p->view.opener_count || p->view.assistant_count)) {r=fail(e,LIE_INVALID,"Original marker availability differs from sequences");goto done;}
    p->view.markers_available=available;
done:release_json(p,&d,text,bytes,reserved);return r;
}
static lie_status grammar(lie_original_artifacts *p,int dir,int model,const lie_original_artifacts_options *o,lie_error *e) {
    mj_document d={0};char *text=NULL,*info=NULL;size_t bytes=0,n=0;uint32_t reserved=0;
    lie_status r=read_json(p,dir,"grammar-tokenizer-info.json",&d,&text,&bytes,&reserved,e);if(r!=LIE_OK)goto done;
    const mj_value *root=d.values,*stops=member(&d,root,"stop_ids"),*length=member(&d,root,"artifact_bytes");uint32_t vocab;
    if(!equal(member(&d,root,"schema"),"lie-original-grammar-tokenizer-v1") || !equal(member(&d,root,"xgrammar_version"),"0.2.8") ||
       !equal(member(&d,root,"transformers_version"),"5.17.0") || !equal(member(&d,root,"tokenizers_version"),"0.23.1") ||
       !uint_value(member(&d,root,"vocabulary"),&vocab) || vocab!=o->vocabulary || !stops || stops->kind!=MJ_ARRAY || stops->count!=o->stop_count ||
       !length || length->kind!=MJ_NUMBER || !length->is_uint || length->integer>64*MIB) {
        r=fail(e,LIE_INVALID,"Original TokenizerInfo metadata differs from model/library");goto done;
    }
    for(uint32_t i=0;i<o->stop_count;++i) {uint32_t id;if(!uint_value(mj_at(&d,stops,i),&id) || id!=(uint32_t)o->stop_ids[i]) {
            r=fail(e,LIE_INVALID,"Original TokenizerInfo ordered stop IDs differ");goto done;}}
    r=metadata_digest(model,"tokenizer.json",member(&d,root,"tokenizer_sha256"),e);if(r!=LIE_OK)goto done;
    r=read_file(p,dir,"grammar-tokenizer-info",64*MIB,&info,&n,e);if(r!=LIE_OK)goto done;
    if(n!=length->integer || memchr(info,0,n) || !digest_match(info,n,member(&d,root,"artifact_sha256"))) {
        r=fail(e,LIE_INVALID,"Original TokenizerInfo bytes differ from provenance");goto done;
    }
    p->view.tokenizer_info=info;p->view.tokenizer_info_bytes=n;info=NULL;
done:if(info) {p->bytes-=n+1;free(info);}release_json(p,&d,text,bytes,reserved);return r;
}
static lie_status image(lie_original_artifacts *p,int dir,mj_document *d,const mj_value *v,const char *name,
    const char *file,lie_cuda_logprob_lse_image *out,lie_error *e) {
    const mj_value *symbol=member(d,v,"symbol"),*artifacts=member(d,v,"artifacts"),*record=member(d,artifacts,file);
    const mj_value *length=member(d,record,"bytes");uint32_t warps,ctas,shared,args;
    if(!symbol || symbol->kind!=MJ_STRING || !symbol->text[0] || strlen(symbol->text)>=sizeof(out->symbol) ||
       strspn(symbol->text,"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_.$")!=strlen(symbol->text) ||
       !uint_value(member(d,v,"warps"),&warps) || warps!=4 || !uint_value(member(d,v,"ctas"),&ctas) || ctas!=1 ||
       !uint_value(member(d,v,"shared_bytes"),&shared) || shared>INT32_MAX || !uint_value(member(d,v,"arguments"),&args) || args<2 || args>4 ||
       !length || length->kind!=MJ_NUMBER || !length->is_uint || length->integer<64 || length->integer>16*MIB)
        return fail(e,LIE_INVALID,"Original LSE image descriptor is invalid");
    const mj_value *metadata=member(d,v,"metadata"),*clusters=member(d,metadata,"cluster_dims");uint32_t n;
    if(!equal(member(d,metadata,"name"),symbol->text) || !uint_value(member(d,metadata,"num_warps"),&n) || n!=4 ||
       !uint_value(member(d,metadata,"shared"),&n) || n!=shared ||
       (member(d,metadata,"num_ctas") && (!uint_value(member(d,metadata,"num_ctas"),&n) || n!=1)))
        return fail(e,LIE_INVALID,"Original LSE compiler launch metadata differs");
    if(clusters) {
        if(clusters->kind!=MJ_ARRAY || clusters->count!=3)return fail(e,LIE_INVALID,"Original LSE cluster launch is unsupported");
        for(unsigned i=0;i<3;++i)if(!uint_value(mj_at(d,clusters,i),&n) || n!=1)return fail(e,LIE_INVALID,"Original LSE cluster launch differs");
    }
    const char *options[]={"global_scratch_size","profile_scratch_size","gsan_enabled","launch_cooperative_grid","launch_pdl"};
    for(unsigned i=0;i<5;++i)if(!zero_option(member(d,metadata,options[i])))
        return fail(e,LIE_INVALID,"Original LSE requires zero optional compiler scratch/launch flags");
    char path[64];snprintf(path,sizeof(path),"lse/%s.cubin",name);char *data=NULL;size_t bytes=0;
    lie_status r=read_file(p,dir,path,16*MIB,&data,&bytes,e);if(r!=LIE_OK)return r;
    if(bytes!=length->integer || memcmp(data,"\177ELF",4) || !digest_match(data,bytes,member(d,record,"sha256"))) {
        p->bytes-=bytes+1;free(data);return fail(e,LIE_INVALID,"Original LSE image digest/ELF differs from provenance");
    }
    *out=(lie_cuda_logprob_lse_image){.data=(unsigned char *)data,.bytes=bytes,.warps=warps,.ctas=ctas,.shared_bytes=shared,.arguments=args};
    memcpy(out->symbol,symbol->text,strlen(symbol->text)+1);return LIE_OK;
}
static lie_status lse(lie_original_artifacts *p,int dir,const lie_original_artifacts_options *o,lie_error *e) {
    mj_document d={0};char *text=NULL;size_t bytes=0;uint32_t reserved=0;
    lie_status r=read_json(p,dir,"lse/manifest.json",&d,&text,&bytes,&reserved,e);if(r!=LIE_OK)goto done;
    const mj_value *root=d.values,*target=member(&d,root,"target");uint32_t vocab,stride,sm,warp,original;
    if(!equal(member(&d,root,"original_pin"),PIN) || !equal(member(&d,root,"torch_git"),TORCH) ||
       !equal(member(&d,root,"triton"),"3.7.1+gitf797708c.nv26.7") ||
       !equal(member(&d,root,"source_sha256"),LIE_CUDA_LOGPROB_LSE_SOURCE_SHA256) ||
       !equal(member(&d,target,"backend"),"cuda") || !uint_value(member(&d,target,"arch"),&sm) ||
       !uint_value(member(&d,target,"warp_size"),&warp) || warp!=32 || !uint_value(member(&d,root,"vocabulary"),&vocab) || vocab!=o->vocabulary ||
       !uint_value(member(&d,root,"stride"),&stride) || stride<vocab || !boolean(member(&d,root,"compiled_original_only"),&original) || !original) {
        r=fail(e,LIE_INVALID,"Original LSE manifest differs from frozen source/model/target");goto done;
    }
    p->bundle=(lie_cuda_logprob_lse_bundle){.abi_version=1,.struct_bytes=sizeof(p->bundle),.columns=vocab,.stride=stride,.sm=sm};
    memcpy(p->bundle.source_sha256,LIE_CUDA_LOGPROB_LSE_SOURCE_SHA256,sizeof(p->bundle.source_sha256));
    r=image(p,dir,&d,member(&d,root,"parts"),"parts","parts.cubin",&p->bundle.parts,e);if(r!=LIE_OK)goto done;
    r=image(p,dir,&d,member(&d,root,"finish"),"finish","finish.cubin",&p->bundle.finish,e);if(r!=LIE_OK)goto done;
    lie_cuda_logprob_lse_sizes geometry;r=lie_cuda_logprob_lse_plan(&p->bundle,1,&geometry,e);if(r==LIE_OK)p->view.lse=&p->bundle;
done:release_json(p,&d,text,bytes,reserved);return r;
}
lie_status lie_original_artifacts_open(const char *directory,const char *model,const lie_original_artifacts_options *o,
    lie_original_artifacts **out,lie_error *e) {
    if(!directory || !*directory || !model || !*model || !o || !out || *out || o->abi_version!=1 || o->struct_bytes!=sizeof(*o) ||
       !o->vocabulary || o->vocabulary>INT32_MAX || !o->features || o->features>7 || o->stop_count>65535 ||
       (o->stop_count && !o->stop_ids) || o->host_budget_bytes<sizeof(lie_original_artifacts)+PARSE_RESERVE+MIB || o->host_budget_bytes>SIZE_MAX)
        return fail(e,LIE_INVALID,"Invalid original artifact admission");
    for(uint32_t i=0;i<o->stop_count;++i)if(o->stop_ids[i]<0 || (uint32_t)o->stop_ids[i]>=o->vocabulary)
        return fail(e,LIE_INVALID,"Original artifact stop ID exceeds vocabulary");
    lie_original_artifacts *p=calloc(1,sizeof(*p));if(!p)return LIE_RESOURCE_LIMIT;
    p->creator=pthread_self();p->failed=1;p->budget=o->host_budget_bytes;p->bytes=sizeof(*p);*out=p;
    int dir=open(directory,O_RDONLY|O_DIRECTORY|O_CLOEXEC),metadata=open(model,O_RDONLY|O_DIRECTORY|O_CLOEXEC);
    lie_status r=LIE_OK;if(dir<0 || metadata<0)r=fail(e,LIE_INVALID,"Original artifact/model metadata directory is unavailable");
    if(r==LIE_OK && (o->features&LIE_ORIGINAL_MARKERS))r=markers(p,dir,metadata,o,e);
    if(r==LIE_OK && (o->features&LIE_ORIGINAL_GRAMMAR))r=grammar(p,dir,metadata,o,e);
    if(r==LIE_OK && (o->features&LIE_ORIGINAL_LSE))r=lse(p,dir,o,e);
    if(dir>=0 && close(dir) && r==LIE_OK)r=LIE_BACKEND_FAILED;
    if(metadata>=0 && close(metadata) && r==LIE_OK)r=LIE_BACKEND_FAILED;
    if(r==LIE_OK) {p->view.owned_host_bytes=p->bytes;p->failed=0;}return r;
}
lie_status lie_original_artifacts_get(lie_original_artifacts *p,lie_original_artifacts_view *out,lie_error *e) {
    if(!p || !out)return fail(e,LIE_INVALID,"Missing original artifact owner/view");
    if(!pthread_equal(p->creator,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Original artifacts belong to another thread");
    if(p->failed)return fail(e,LIE_BACKEND_FAILED,"Original artifact startup failed");
    *out=p->view;return LIE_OK;
}
lie_status lie_original_artifacts_close(lie_original_artifacts **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing original artifact handle");
    lie_original_artifacts *p=*out;if(!p)return LIE_OK;
    if(!pthread_equal(p->creator,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Original artifacts belong to another thread");
    free((void *)p->view.openers);free((void *)p->view.assistant);free((void *)p->view.tokenizer_info);
    free((void *)p->bundle.parts.data);free((void *)p->bundle.finish.data);free(p);*out=NULL;return LIE_OK;
}
