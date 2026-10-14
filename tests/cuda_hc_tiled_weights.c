/* SPDX-License-Identifier: MIT */
/* Original-weight byte-layout qualification only; no numerical model forward. */
#include "lie/cuda_qwen_weights.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#define CHECK(x) do { if(!(x)) { fprintf(stderr,"HC weight check failed at %d: %s\n",__LINE__,#x);exit(125); } } while(0)
#define CUDA(x) do { cudaError_t code=(x);if(code!=cudaSuccess) { fprintf(stderr,"CUDA failed: %s\n",cudaGetErrorString(code));exit(125); } } while(0)
static lie_error error;static unsigned fields;static uint64_t compared;
static void ok(lie_status status) { if(status!=LIE_OK)fprintf(stderr,"%s\n",error.message);CHECK(status==LIE_OK); }
static void equal(const char *directory,unsigned ordinal,unsigned up,unsigned tiled,const char *field,const void *data,size_t size) {
    char path[4096];int n=snprintf(path,sizeof(path),"%s/hc-%03u-%s-%s-%s.bin",directory,ordinal,up?"up":"down",tiled?"tiled":"frag",field);
    CHECK(n>0 && (size_t)n<sizeof(path));struct stat st;CHECK(!stat(path,&st) && st.st_size>=0 && (uint64_t)st.st_size==size);
    FILE *f=fopen(path,"rb");CHECK(f);unsigned char chunk[65536];size_t at=0;
    while(at<size) { size_t count=size-at;if(count>sizeof(chunk))count=sizeof(chunk);CHECK(fread(chunk,1,count,f)==count);
        if(memcmp(chunk,(const char*)data+at,count)) {
            size_t i=0;while(i<count && chunk[i]==((const unsigned char*)data)[at+i])++i;
            fprintf(stderr,"Original HC bytes differ: %s byte=%zu\n",path,at+i);CHECK(0);
        }at+=count;
    }
    CHECK(fgetc(f)==EOF && !ferror(f) && !fclose(f));++fields;compared+=size;
}
static void check_host(const char *directory,const lie_qwen_hc_weights *host,unsigned ordinal) {
    lie_qwen_hc_weight_layout l;ok(lie_qwen_hc_weights_layout(host,&l,&error));
    for(unsigned up=0;up<2;++up) {
        lie_affine4_layout raw=up?l.up_raw:l.down_raw;void *source=malloc(raw.bytes);CHECK(source);
        ok(lie_qwen_hc_weights_matrix(host,up,source,raw.bytes,&error));
        for(unsigned tiled=0;tiled<2;++tiled) {
            lie_affine4_layout packed=up?(tiled?l.up_tiled:l.up_frag):(tiled?l.down_tiled:l.down_frag);
            void *out=malloc(packed.bytes);CHECK(out);
            ok(tiled?lie_affine4_pack_tiled(raw.rows,raw.columns,source,raw.bytes,out,packed.bytes,&error):
                     lie_affine4_pack(raw.rows,raw.columns,source,raw.bytes,out,packed.bytes,&error));
            equal(directory,ordinal,up,tiled,"words",out,packed.words_bytes);
            equal(directory,ordinal,up,tiled,"scales",(char*)out+packed.scales_offset,packed.biases_offset-packed.scales_offset);
            equal(directory,ordinal,up,tiled,"biases",(char*)out+packed.biases_offset,packed.bytes-packed.biases_offset);free(out);
        }free(source);
    }
}
static void check_device(const char *directory,const lie_cuda_qwen_hc_weights *hc,unsigned ordinal) {
    for(unsigned up=0;up<2;++up)for(unsigned tiled=0;tiled<2;++tiled) {
        const lie_cuda_qwen_matrix *m=up?(tiled?&hc->up_tiled:&hc->up):(tiled?&hc->down_tiled:&hc->down);
        lie_cuda_span spans[]={m->words,m->scales,m->biases};const char *names[]={"words","scales","biases"};
        for(unsigned i=0;i<3;++i) { void *out=malloc(spans[i].bytes);CHECK(out);
            CUDA(cudaMemcpy(out,spans[i].data,spans[i].bytes,cudaMemcpyDeviceToHost));
            equal(directory,ordinal,up,tiled,names[i],out,spans[i].bytes);free(out);
        }
    }
}
int main(int argc,char **argv) {
    CHECK(argc==4 && (!strcmp(argv[3],"host") || !strcmp(argv[3],"device")));
    lie_weight_index *idx=NULL;lie_qwen_mlx_config config;lie_qwen_model_weights *host=NULL;
    ok(lie_weight_index_open(argv[1],&idx,&error));ok(lie_qwen_mlx_config_load(idx,&config,&error));
    CHECK(config.layers==48 && config.hidden==2560 && config.hc_streams==4 && config.hc_lowrank==320);
    ok(lie_qwen_model_weights_bind(idx,&config,&host,&error));
    if(!strcmp(argv[3],"host")) {
        check_host(argv[2],lie_qwen_model_weights_mixer(host),0);
        for(unsigned layer=0;layer<config.layers;++layer)for(unsigned h=0;h<2;++h)
            check_host(argv[2],lie_qwen_model_weights_layer(host,layer)->hc[h],1+layer*2+h);
        CHECK(fields==1164);
    } else {
        ok(lie_qwen_model_weights_verify(host,&error));
        lie_cuda_qwen_weight_options limits={3ull*1024*1024*1024,1024ull*1024*1024};lie_cuda_qwen_weights *w=NULL;
        ok(lie_cuda_qwen_weights_create(host,&limits,&w,&error));const unsigned groups[]={0,1,2,4,48,49};
        for(unsigned i=0;i<6;++i) {
            unsigned group=groups[i];lie_qwen_model_weight_group planned;ok(lie_qwen_model_weights_group(host,group,&planned,&error));
            ok(lie_cuda_qwen_weights_load(w,group,&error));ok(lie_cuda_qwen_weights_pin(w,&error));
            if(!group)check_device(argv[2],&lie_cuda_qwen_weights_global(w)->mixer,0);
            else if(group<=config.layers)for(unsigned h=0;h<2;++h)
                check_device(argv[2],&lie_cuda_qwen_weights_layer(w,group-1)->hc[h],1+(group-1)*2+h);
            lie_cuda_qwen_weight_state st;ok(lie_cuda_qwen_weights_snapshot(w,&st,&error));CHECK(st.device_bytes==planned.packed_bytes);
            CHECK(lie_cuda_qwen_weights_unload(w,group,&error)==LIE_INVALID);
            ok(lie_cuda_qwen_weights_unpin(w,&error));ok(lie_cuda_qwen_weights_unload(w,group,&error));
        }
        CHECK(fields==108);ok(lie_cuda_qwen_weights_close(&w,&error));
    }
    lie_qwen_model_weights_close(&host);lie_weight_index_close(&idx);
    printf("{\"scope\":\"original-HC-%s-byte-layout\",\"fields\":%u,\"bytes_compared\":%llu,\"all_fields_exact\":true,\"exit_code\":0}\n",argv[3],fields,(unsigned long long)compared);return 0;
}
