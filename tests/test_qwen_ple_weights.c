/* SPDX-License-Identifier: MIT */
/* Synthetic checkpoint I/O only. No CPU model forward. */
#include "lie/qwen_ple_weights.h"
#include "lie/qwen_ple_host.h"
#include "lie/qwen_weight_sources.h"
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
static size_t reads,fail_at,interrupt_at,short_at,largest;
static lie_status impossible_dispatch(void *arg,uint32_t count,lie_io_item item,void *context,lie_error *e) {
    (void)arg;(void)count;(void)item;(void)context;(void)e;assert(!"Overlapping PLE dispatcher must refuse before work");return LIE_BACKEND_FAILED;
}
ssize_t __real_pread(int,void*,size_t,off_t);
ssize_t __wrap_pread(int fd,void *p,size_t n,off_t at) {
    ++reads;if(n>largest)largest=n;
    if(reads==fail_at) { errno=EIO;return -1; }
    if(reads==interrupt_at) { errno=EINTR;return -1; }
    if(reads==short_at && n>1)n=1;
    return __real_pread(fd,p,n,at);
}
static char header[32768],index_json[32768];static size_t hlen,ilen,total;static unsigned tensors;
static unsigned char payload[2*1024*1024];
static void append(char *p,size_t *at,const char *fmt,...) { va_list ap;va_start(ap,fmt);int n=vsnprintf(p+*at,32768-*at,fmt,ap);va_end(ap);assert(n>0 && (size_t)n<32768-*at);*at+=(size_t)n; }
static void write_all(int fd,const void *p,size_t n) { const char *s=p;while(n) { ssize_t k=write(fd,s,n);assert(k>0);s+=k;n-=(size_t)k; } }
static size_t tensor(const char *name,const char *dtype,const char *shape,size_t n) {
    assert(n<=sizeof(payload)-total);size_t at=total;
    append(header,&hlen,"%s\"%s\":{\"dtype\":\"%s\",\"shape\":[%s],\"data_offsets\":[%zu,%zu]}",tensors?",":"",name,dtype,shape,total,total+n);
    append(index_json,&ilen,"%s\"%s\":\"all.safetensors\"",tensors?",":"",name);++tensors;total+=n;return at;
}
static size_t matrix(const char *stem,unsigned rows,unsigned dims) {
    size_t at=total;for(unsigned j=0;j<3;++j) {
        char name[256],shape[64];snprintf(name,sizeof(name),"%s.%s",stem,j==0?"weight":j==1?"scales":"biases");snprintf(shape,sizeof(shape),"%u,%u",rows,dims/(j?32:8));
        tensor(name,j?"BF16":"U32",shape,(size_t)rows*dims/(j?16:2));
    }return at;
}
static void u64(size_t offset,const uint64_t *v,size_t n) { for(size_t i=0;i<n;++i)for(unsigned j=0;j<8;++j)payload[offset+i*8+j]=(unsigned char)(v[i]>>(j*8)); }
int main(void) {
    lie_error e={0};lie_qwen_mlx_config c={.layers=2,.hidden=512,.hc_streams=2,.bits=4,.group_size=32,.vocab=101,.ple_count=1,.ple_layers={1},.ple_eos=99,.ple_dim=64,.ple_kernel=4,.ngram_size=3,.ngram_heads=1,.ngram_vocab_base=17,.ngram_divisor=4,.ngram_seed=1234,.ngram_shards=2};
    lie_qwen_ngram *plan=NULL;lie_qwen_ngram_info ni;assert(lie_qwen_ngram_create(&c,0,&plan,&e)==LIE_OK);assert(lie_qwen_ngram_get_info(plan,&ni,&e)==LIE_OK && ni.rows==36);lie_qwen_ngram_destroy(&plan);
    append(header,&hlen,"{");append(index_json,&ilen,"{\"weight_map\":{");
    const char *stem="language_model.model.layers.1.ple";char name[256];size_t proj[2],table[2],constant[3],params[4];
    for(unsigned j=0;j<2;++j) { snprintf(name,sizeof(name),"%s.%s",stem,j?"value_proj":"key_proj");proj[j]=matrix(name,j?512:1024,64); }
    const char *cn[]={"layer_multipliers","ngram_heads_offsets","ngram_heads_vocab_sizes"};
    for(unsigned j=0;j<3;++j) { snprintf(name,sizeof(name),"%s.ple_embedding.%s",stem,cn[j]);constant[j]=tensor(name,"I64",j?"2":"3",j?16:24); }
    const char *pn[]={"norm_key.weight","norm_query.weight","norm_conv.weight","conv1d.weight"};
    for(unsigned j=0;j<4;++j) { snprintf(name,sizeof(name),"%s.%s",stem,pn[j]);params[j]=tensor(name,"BF16",j==3?"1024,4,1":"1024",j==3?8192:2048); }
    for(unsigned j=0;j<2;++j) { snprintf(name,sizeof(name),j?"%s.ple_embedding.ngram_embedding.shards.%u":"%s.ple_embedding.ngram_embedding.shard_%u",stem,j);table[j]=matrix(name,j?29:7,32); }
    tensor("language_model.model.embed_tokens.weight","BF16","1,1",2);
    snprintf(name,sizeof(name),"%s.ple_embedding.ngram_embedding.weight_scale",stem);size_t scale_at=tensor(name,"F32","1,1",4);
    size_t big=matrix("big",65538,32);append(header,&hlen,"}");append(index_json,&ilen,"}}");
    for(size_t j=0;j<total;++j)payload[j]=(unsigned char)(j*73+j/11);
    /* Original scalar.numel()==1 also admits a 1x1 tensor. */
    payload[scale_at]=0;payload[scale_at+1]=0;payload[scale_at+2]=0x20;payload[scale_at+3]=0xbf;
    u64(constant[0],ni.multipliers,3);u64(constant[1],ni.offsets,2);u64(constant[2],ni.sizes,2);
    for(unsigned j=0;j<4;++j)for(unsigned k=0;k<(j==3?4096:1024);++k) { payload[params[j]+k*2]=0x80;payload[params[j]+k*2+1]=0x3f; }
    char dir[]="ple-weights-XXXXXX";assert(mkdtemp(dir));int fd=open(dir,O_RDONLY|O_DIRECTORY);assert(fd>=0);
    int shard=openat(fd,"all.safetensors",O_RDWR|O_CREAT|O_EXCL,0600);assert(shard>=0);unsigned char prefix[8];for(unsigned j=0;j<8;++j)prefix[j]=(unsigned char)((uint64_t)hlen>>(8*j));write_all(shard,prefix,8);write_all(shard,header,hlen);write_all(shard,payload,total);
    int map=openat(fd,"model.safetensors.index.json",O_WRONLY|O_CREAT|O_EXCL,0600);assert(map>=0);write_all(map,index_json,ilen);assert(!close(map));
    lie_weight_index *idx=NULL;assert(lie_weight_index_open(dir,&idx,&e)==LIE_OK);lie_qwen_ple_weights *w=NULL;size_t before=reads;
    lie_status open_status=lie_qwen_ple_weights_open(idx,&c,0,&w,&e);
    if(open_status!=LIE_OK || reads!=before)fprintf(stderr,"PLE open status=%u reads=%zu before=%zu error=%s\n",(unsigned)open_status,reads,before,e.message);
    assert(open_status==LIE_OK && reads==before);
    lie_qwen_ple_sources sources;assert(lie_qwen_ple_weights_sources(w,&sources,&e)==LIE_OK && reads==before && sources.table_scale.info && sources.table_scale.info->dtype==LIE_WEIGHT_F32);
    float table_scale=7.f;assert(lie_qwen_ple_weights_scale(w,&table_scale,&e)==LIE_OK && table_scale==-.625f);
    table_scale=7.f;fail_at=reads+1;assert(lie_qwen_ple_weights_scale(w,&table_scale,&e)==LIE_BACKEND_FAILED && table_scale==7.f);fail_at=0;
    lie_qwen_ple_weight_layout l;assert(lie_qwen_ple_weights_layout(w,&l,&e)==LIE_OK && l.metadata_bytes==56 && l.table_rows==36 && l.table_bytes==720);
    const uint64_t ids[]={7,6,8,7,35,0,1,1};lie_affine4_layout gl;size_t need;
    assert(lie_qwen_ple_weights_gather_layout(w,8,&gl,&need,&e)==LIE_OK);unsigned char out[161];void *scratch=malloc(need);assert(scratch);
    lie_affine4_gather_stats st={0};assert(lie_qwen_ple_weights_gather(w,ids,8,out+1,160,scratch,need,&st,&e)==LIE_INVALID);
    assert(lie_qwen_ple_weights_check(w,&e)==LIE_OK);
    assert(lie_qwen_ple_weights_gather(w,ids,8,out+1,160,scratch,need,&st,&e)==LIE_OK && st.rows==8 && st.unique_rows==6 && st.read_calls==12 && st.source_bytes==120 && st.staged_bytes==160);
    for(unsigned row=0;row<8;++row) { unsigned shard_id=ids[row]>=7,local=(unsigned)ids[row]-(shard_id?7:0),nr=shard_id?29:7;
        assert(!memcmp(out+1+row*16,payload+table[shard_id]+local*16,16));
        for(unsigned plane=1;plane<3;++plane)assert(!memcmp(out+1+(plane==1?gl.scales_offset:gl.biases_offset)+row*2,payload+table[shard_id]+nr*(plane==1?16:18)+local*2,2));
    }
    /* Same bytes through the selected original mapped path, retaining both
     * duplicate rows. Two tensor shards in the same file form a single group. */
    lie_qwen_ple_host_sizes hp;assert(lie_qwen_ple_host_plan(w,8,16,&hp,&e)==LIE_OK && hp.groups==1 && hp.mapped_virtual_bytes==8+hlen+total);
    lie_qwen_ple_host *host=NULL;before=reads;
    assert(lie_qwen_ple_host_create(w,16,hp.own_host_bytes-1,&host,&e)==LIE_RESOURCE_LIMIT && !host && reads==before);
    assert(lie_qwen_ple_host_create(w,16,hp.own_host_bytes,&host,&e)==LIE_OK && reads==before);
    void *hs=malloc(hp.scratch_bytes);unsigned char mapped[160];assert(hs);
    lie_affine4_gather_stats mst={0};assert(lie_qwen_ple_host_gather(host,ids,8,mapped,160,hs,hp.scratch_bytes,&mst,NULL,&e)==LIE_OK && reads==before);
    assert(!memcmp(mapped,out+1,160) && mst.rows==8 && !mst.unique_rows && mst.read_calls==3 && mst.source_bytes==160 && mst.staged_bytes==160);
    assert(lie_qwen_ple_host_gather(host,ids,8,mapped,159,hs,hp.scratch_bytes,&mst,NULL,&e)==LIE_BUFFER_SMALL);
    uint64_t bad_ids[8];memcpy(bad_ids,ids,sizeof(ids));bad_ids[7]=36;lie_affine4_gather_stats old_mst=mst;
    assert(lie_qwen_ple_host_gather(host,bad_ids,8,mapped,160,hs,hp.scratch_bytes,&mst,NULL,&e)==LIE_INVALID && !memcmp(mapped,out+1,160) && !memcmp(&mst,&old_mst,sizeof(mst)));
    lie_io_batch *overlapping=hs;*overlapping=(lie_io_batch){NULL,impossible_dispatch};
    assert(lie_qwen_ple_host_gather(host,ids,8,mapped,160,hs,hp.scratch_bytes,&mst,overlapping,&e)==LIE_INVALID && !memcmp(mapped,out+1,160) && !memcmp(&mst,&old_mst,sizeof(mst)));
    free(hs);assert(lie_qwen_ple_host_close(&host,&e)==LIE_OK && !host);
    lie_affine4_gather_stats saved=st;unsigned char saved_out[161];memcpy(saved_out,out,sizeof(out));before=reads;
    uint64_t invalid[8];memcpy(invalid,ids,sizeof(ids));invalid[7]=36;
    assert(lie_qwen_ple_weights_gather(w,invalid,8,out+1,160,scratch,need,&st,&e)==LIE_INVALID && reads==before && !memcmp(&saved,&st,sizeof(st)) && !memcmp(saved_out,out,sizeof(out)));
    assert(lie_qwen_ple_weights_gather(w,ids,8,out,159,scratch,need,&st,&e)==LIE_BUFFER_SMALL && reads==before);
    assert(lie_qwen_ple_weights_gather(w,ids,8,out,160,scratch,need-1,&st,&e)==LIE_BUFFER_SMALL && reads==before);
    assert(lie_qwen_ple_weights_gather(w,ids,8,scratch,160,scratch,need,&st,&e)==LIE_INVALID && reads==before);
    assert(lie_qwen_ple_weights_gather(w,ids,8,out,160,(char*)scratch+1,need,&st,&e)==LIE_INVALID && reads==before);
    fail_at=reads+2;assert(lie_qwen_ple_weights_gather(w,ids,8,out+1,160,scratch,need,&st,&e)==LIE_BACKEND_FAILED && !memcmp(&saved,&st,sizeof(st)));fail_at=0;
    interrupt_at=reads+1;short_at=reads+3;assert(lie_qwen_ple_weights_gather(w,ids,8,out+1,160,scratch,need,&st,&e)==LIE_OK && !memcmp(saved_out+1,out+1,160));interrupt_at=short_at=0;
    fail_at=reads+1;assert(lie_qwen_ple_weights_check(w,&e)==LIE_BACKEND_FAILED);fail_at=0;assert(lie_qwen_ple_weights_gather(w,ids,8,out,160,scratch,need,&st,&e)==LIE_INVALID);assert(lie_qwen_ple_weights_check(w,&e)==LIE_OK);
    unsigned char *p=malloc(l.key_raw.bytes+1);assert(p);
    for(unsigned j=0;j<2;++j) { size_t n=j?l.value_raw.bytes:l.key_raw.bytes;assert(lie_qwen_ple_weights_matrix(w,j,p+1,n,&e)==LIE_OK && !memcmp(p+1,payload+proj[j],n)); }free(p);
    p=malloc(l.parameter_bytes+2);assert(p);memset(p,0xa5,l.parameter_bytes+2);
    for(unsigned mode=1;mode<=2;++mode) { assert(lie_qwen_ple_weights_parameters(w,(lie_qwen_norm_mode)mode,p+1,l.parameter_bytes,&e)==LIE_OK);
        for(size_t j=0;j<l.conv_offset;j+=4) { uint32_t u=(uint32_t)p[j+1]|((uint32_t)p[j+2]<<8)|((uint32_t)p[j+3]<<16)|((uint32_t)p[j+4]<<24);assert(u==(mode==LIE_QWEN_NORM_SCALE?0x3f800000u:0x40000000u)); }
        assert(!memcmp(p+1+l.conv_offset,payload+params[3],8192) && p[0]==0xa5 && p[l.parameter_bytes+1]==0xa5);
    }free(p);free(scratch);
    /* Coalescing must split at the fixed 1 MiB window and retain row order. */
    lie_affine4 *b=NULL;assert(lie_weight_index_affine4(idx,"big",&b,&e)==LIE_OK);const lie_affine4 *views[]={b};
    assert(lie_affine4_gather_layout(65538,32,&gl,&need,&e)==LIE_OK);scratch=malloc(need);p=malloc(gl.bytes);lie_affine4_row *selection=malloc(65538*sizeof(*selection));assert(scratch&&p&&selection);
    for(unsigned j=0;j<65538;++j)selection[j]=(lie_affine4_row){0,65537-j};
    largest=0;
    assert(lie_affine4_gather(views,1,selection,65538,p,gl.bytes,scratch,need,&st,&e)==LIE_OK && st.unique_rows==65538 && st.read_calls==6 && largest==1048576);
    for(unsigned plane=0;plane<3;++plane)for(unsigned j=0;j<65538;++j) { size_t offset=plane==0?0:plane==1?gl.scales_offset:gl.biases_offset,rb=plane?2:16;assert(!memcmp(p+offset+j*rb,payload+big+offset+(65537-j)*rb,rb)); }
    free(scratch);free(p);free(selection);lie_affine4_close(&b);
    lie_qwen_ple_weights_close(&w);c.ple_dim=128;assert(lie_qwen_ple_weights_open(idx,&c,0,&w,&e)==LIE_INVALID && !w);c.ple_dim=64;
    c.ngram_seed++;assert(lie_qwen_ple_weights_open(idx,&c,0,&w,&e)==LIE_OK);assert(lie_qwen_ple_weights_check(w,&e)==LIE_INVALID);lie_qwen_ple_weights_close(&w);c.ngram_seed--;
    assert(lie_qwen_ple_weights_open(idx,&c,0,&w,&e)==LIE_OK && lie_qwen_ple_weights_check(w,&e)==LIE_OK);
    assert(lie_qwen_ple_host_create(w,16,UINT64_MAX,&host,&e)==LIE_OK);hs=malloc(hp.scratch_bytes);assert(hs);assert(!ftruncate(shard,0));
    assert(lie_qwen_ple_host_gather(host,ids,8,mapped,160,hs,hp.scratch_bytes,&mst,NULL,&e)==LIE_BACKEND_FAILED && !memcmp(&mst,&old_mst,sizeof(mst)));
    free(hs);assert(lie_qwen_ple_host_close(&host,&e)==LIE_OK);
    scratch=malloc(1048576+8*24);assert(scratch);assert(lie_qwen_ple_weights_gather(w,ids,8,out,160,scratch,1048576+8*24,&st,&e)==LIE_BACKEND_FAILED);free(scratch);
    lie_qwen_ple_weights_close(&w);lie_qwen_ple_weights_close(&w);lie_weight_index_close(&idx);
    assert(!close(shard) && !unlinkat(fd,"all.safetensors",0) && !unlinkat(fd,"model.safetensors.index.json",0) && !close(fd) && !rmdir(dir));
    puts("PLE lazy binding, verified hash constants, sparse gather and I/O failures: PASS (CPU ONLY)");return 0;
}
