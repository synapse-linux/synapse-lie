/* SPDX-License-Identifier: MIT */
/* Synthetic safetensors byte/ownership controls only. No CPU model forward. */
#include "lie/qwen_mtp_weights.h"
#include "lie/qwen_draft_weights.h"
#include "qwen_model_fixture.h"
#include <assert.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
static size_t reads,fail_read;
static unsigned fail_alloc;
ssize_t __real_pread(int,void *,size_t,off_t);
ssize_t __wrap_pread(int fd,void *dst,size_t n,off_t at) {
    if(++reads==fail_read) { errno=EIO;return -1; }return __real_pread(fd,dst,n,at);
}
void *__real_calloc(size_t,size_t);
void *__wrap_calloc(size_t n,size_t size) { if(fail_alloc && --fail_alloc==0)return NULL;return __real_calloc(n,size); }
static void require(lie_status s,lie_error *e) { if(s!=LIE_OK)fprintf(stderr,"%s\n",e->message);assert(s==LIE_OK); }
int main(void) {
    qwen_model_fixture f;qwen_model_fixture_create_mtp(&f);lie_error e={0};lie_weight_index *idx=NULL;
    require(lie_weight_index_open(f.directory,&idx,&e),&e);size_t before=reads;
    lie_qwen_model_weights *model=NULL,*base=NULL;require(lie_qwen_model_weights_bind(idx,&f.config,&model,&e),&e);
    assert(reads==before && lie_qwen_model_weights_groups(model)==5);
    const lie_qwen_mtp_weights *mtp=lie_qwen_model_weights_mtp(model);assert(mtp);
    lie_qwen_mtp_weight_view v;require(lie_qwen_mtp_weights_view(mtp,&v,&e),&e);
    assert(v.layer && v.layer->attention && !v.layer->gdn && v.layer->moe && v.mixer);
    assert(v.fc_raw[0].rows==512 && v.fc_raw[1].columns==512 && v.norm_bytes[0]==2048 && v.norm_bytes[1]==2048);
    assert(v.layer->hc_layout[0].down_raw.rows==33 && v.layer->hc_layout[1].down_raw.rows==33 && v.mixer_layout.down_raw.rows==32);
    lie_qwen_mlx_config config=f.config;
    lie_qwen_draft_selection unused={.abi_version=99};
    require(lie_qwen_model_weights_bind_load(idx,&config,0,&unused,&base,&e),&e);
    assert(reads==before && lie_qwen_model_weights_groups(base)==4 && !lie_qwen_model_weights_mtp(base));
    assert(config.mtp_layers==1 && lie_qwen_model_weights_checkpoint_config(base)->mtp_layers==1);
    assert(lie_qwen_model_weights_config(base)->mtp_layers==0);
    assert(lie_qwen_model_weights_config(model)->mtp_layers==1 && lie_qwen_model_weights_checkpoint_config(model)->mtp_layers==1);
    config.mtp_layers=0;assert(lie_qwen_model_weights_checkpoint_config(base)->mtp_layers==1);
    assert(!lie_qwen_model_weights_checkpoint_config(NULL));
    lie_qwen_model_weights *rejected=NULL;
    assert(lie_qwen_model_weights_bind_load(idx,&f.config,2,NULL,&rejected,&e)==LIE_INVALID && !rejected && reads==before);
    assert(lie_qwen_model_weights_bind_load(idx,&f.config,1,&unused,&rejected,&e)==LIE_INVALID && !rejected && reads==before);
    for(unsigned i=0;i<4;++i) {
        lie_qwen_model_weight_group a,b;require(lie_qwen_model_weights_group(model,i,&a,&e),&e);require(lie_qwen_model_weights_group(base,i,&b,&e),&e);
        assert(a.payload_bytes==b.payload_bytes && a.packed_bytes==b.packed_bytes && a.staging_bytes==b.staging_bytes && a.temporary_device_bytes==b.temporary_device_bytes);
    }
    lie_qwen_draft_weight_view d;require(lie_qwen_draft_weights_view(lie_qwen_model_weights_draft(model),&d,&e),&e);
    lie_qwen_model_weight_group g;require(lie_qwen_model_weights_group(model,4,&g,&e),&e);
    size_t draft_bytes=d.fragment.bytes+((d.fragment.bytes%16)?16-d.fragment.bytes%16:0)+d.ids_bytes;
    draft_bytes=(draft_bytes+15u)&~(size_t)15u;
    assert(g.packed_bytes==draft_bytes+v.group.packed_bytes && g.payload_bytes==d.raw.bytes+v.group.payload_bytes);
    assert(!lie_qwen_model_weights_draft(base));
    lie_qwen_model_weight_info all,old;require(lie_qwen_model_weights_info(model,&all,&e),&e);require(lie_qwen_model_weights_info(base,&old,&e),&e);
    assert(all.packed_bytes==old.packed_bytes+g.packed_bytes && all.payload_bytes==old.payload_bytes+g.payload_bytes);
    assert(lie_qwen_model_weights_group(model,5,&g,&e)==LIE_INVALID);
    assert(lie_qwen_model_weights_groups(NULL)==0 && !lie_qwen_model_weights_mtp(NULL));

    size_t capacity=v.fc_raw[0].bytes;unsigned char *out=malloc(capacity+1),*original=malloc(capacity);assert(out && original);
    const char *names[]={"language_model.mtp.fc_embedding","language_model.mtp.fc_hidden"};
    for(unsigned i=0;i<2;++i) {
        before=reads;assert(lie_qwen_mtp_weights_matrix(mtp,i,out,capacity-1,&e)==LIE_BUFFER_SMALL && reads==before);
        require(lie_qwen_mtp_weights_matrix(mtp,i,out,capacity,&e),&e);
        const char *suffix[]={"weight","scales","biases"};const size_t offsets[]={0,v.fc_raw[i].scales_offset,v.fc_raw[i].biases_offset};
        for(unsigned part=0;part<3;++part) {
            char name[128];snprintf(name,sizeof(name),"%s.%s",names[i],suffix[part]);size_t at=lie_weight_index_find(idx,name);
            const lie_weight_info *info=lie_weight_index_at(idx,at);assert(info);
            require(lie_weight_index_read(idx,at,0,original,info->bytes,&e),&e);assert(!memcmp(out+offsets[part],original,info->bytes));
        }
        before=reads;assert(lie_qwen_mtp_weights_norm(mtp,i,LIE_QWEN_NORM_SCALE,out+1,v.norm_bytes[i]-1,&e)==LIE_BUFFER_SMALL && reads==before);
        for(unsigned mode=1;mode<=2;++mode) {
            require(lie_qwen_mtp_weights_norm(mtp,i,(lie_qwen_norm_mode)mode,out+1,v.norm_bytes[i],&e),&e);
            const unsigned char expected[2][4]={{0,0,0x80,0x3f},{0,0,0,0x40}};
            for(size_t j=0;j<v.norm_bytes[i];j+=4)assert(!memcmp(out+1+j,expected[mode-1],4));
        }
        fail_read=reads+1;assert(lie_qwen_mtp_weights_matrix(mtp,i,out,capacity,&e)==LIE_BACKEND_FAILED);fail_read=0;
        fail_read=reads+1;assert(lie_qwen_mtp_weights_norm(mtp,i,LIE_QWEN_NORM_SCALE,out,capacity,&e)==LIE_BACKEND_FAILED);fail_read=0;
    }
    before=reads;assert(lie_qwen_mtp_weights_norm(mtp,0,(lie_qwen_norm_mode)0,out,capacity,&e)==LIE_INVALID && reads==before);
    assert(lie_qwen_mtp_weights_norm(mtp,2,LIE_QWEN_NORM_SCALE,out,capacity,&e)==LIE_INVALID);
    assert(lie_qwen_mtp_weights_matrix(mtp,2,out,capacity,&e)==LIE_INVALID);

    lie_qwen_mtp_weights *standalone=NULL;
    /* Top-level and nested FC-view allocation failures retain no partial owner. */
    for(unsigned at=1;at<=3;++at) { fail_alloc=at;assert(lie_qwen_mtp_weights_open(idx,&f.config,&standalone,&e)!=LIE_OK && !standalone);fail_alloc=0; }
    require(lie_qwen_mtp_weights_open(idx,&f.config,&standalone,&e),&e);
    lie_qwen_mtp_weights *saved=standalone;assert(lie_qwen_mtp_weights_open(idx,&f.config,&standalone,&e)==LIE_INVALID && standalone==saved);
    lie_qwen_mtp_weights_close(&standalone);lie_qwen_mtp_weights_close(&standalone);
    config=f.config;config.mtp_layers=2;assert(lie_qwen_mtp_weights_open(idx,&config,&standalone,&e)==LIE_INVALID && !standalone);
    config=f.config;config.hc_streams=2;assert(lie_qwen_mtp_weights_open(idx,&config,&standalone,&e)==LIE_INVALID && !standalone);
    lie_qwen_model_weights_close(&base);lie_qwen_model_weights_close(&model);lie_weight_index_close(&idx);qwen_model_fixture_close(&f);

    qwen_model_fixture_create(&f);require(lie_weight_index_open(f.directory,&idx,&e),&e);f.config.mtp_layers=1;before=reads;
    assert(lie_qwen_model_weights_bind(idx,&f.config,&model,&e)==LIE_INVALID && !model && reads==before);
    require(lie_qwen_model_weights_bind_load(idx,&f.config,0,&unused,&model,&e),&e);
    assert(!lie_qwen_model_weights_mtp(model) && !lie_qwen_model_weights_draft(model) && reads==before);
    assert(lie_qwen_model_weights_checkpoint_config(model)->mtp_layers==1 && lie_qwen_model_weights_config(model)->mtp_layers==0);
    lie_qwen_model_weights_close(&model);
    lie_weight_index_close(&idx);qwen_model_fixture_close(&f);free(out);free(original);
    puts("Complete MTP catalogue, unchanged main groups, raw FC bytes, norms and ownership faults PASS (HOST BYTES ONLY)");return 0;
}
