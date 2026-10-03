/* SPDX-License-Identifier: MIT */
/* PLE tensor naming/geometry follows TensorFold weights.py at
 * 191188075bca56a7c71074a79375eb4c1cb22e1c. Bounded C17 ownership/I/O are LIE.
 * Copyright (c) 2026 TensorFold contributors; retained MIT notice. */
#include "lie/qwen_ple_weights.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
_Static_assert(sizeof(float)==4 && FLT_RADIX==2 && FLT_MANT_DIG==24,"IEEE binary32 required");
struct lie_qwen_ple_weights {
    const lie_weight_index *index;lie_qwen_ngram *ngram;
    lie_affine4 *matrix[2],*table[4096];uint64_t ends[4096];
    size_t constant[3],parameter[4];uint32_t wide,taps,shards,head_dim,checked;
    lie_qwen_ple_weight_layout layout;
};
static lie_status fail(lie_error *e,lie_status s,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return s; }
void lie_qwen_ple_weights_close(lie_qwen_ple_weights **p) {
    if(p && *p) { for(unsigned i=0;i<2;++i)lie_affine4_close(&(*p)->matrix[i]);for(unsigned i=0;i<(*p)->shards;++i)lie_affine4_close(&(*p)->table[i]);
        lie_qwen_ngram_destroy(&(*p)->ngram);free(*p);*p=NULL; }
}
lie_status lie_qwen_ple_weights_open(const lie_weight_index *idx,const lie_qwen_mlx_config *c,uint32_t ordinal,lie_qwen_ple_weights **out,lie_error *e) {
    if(!idx || !c || !out || *out || !c->hidden || c->hidden>65536 || c->hidden%512 || !c->hc_streams || c->hc_streams>8 ||
       (c->hc_streams&(c->hc_streams-1)) || !c->ple_kernel || c->ple_kernel>32 || !c->ngram_shards || c->ngram_shards>4096 ||
       c->bits!=4 || c->group_size!=32 || ordinal>=c->ple_count || ordinal>=LIE_QWEN_MLX_PLE_LAYERS ||
       c->ple_layers[ordinal]>=c->layers || c->ple_layers[ordinal]>=LIE_QWEN_MLX_LAYERS) return fail(e,LIE_INVALID,"Invalid PLE configuration or handle");
    lie_qwen_ple_weights *w=calloc(1,sizeof(*w));if(!w)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate PLE weight binding");
    w->index=idx;w->wide=c->hidden*c->hc_streams;w->taps=c->ple_kernel;w->shards=c->ngram_shards;
    lie_status s=lie_qwen_ngram_create(c,ordinal,&w->ngram,e);if(s!=LIE_OK)goto error;
    lie_qwen_ngram_info ni;lie_qwen_ngram_get_info(w->ngram,&ni,e);w->head_dim=ni.head_dim;w->layout.table_rows=ni.rows;
    const char *names[]={"key_proj","value_proj"};char stem[160],name[240];snprintf(stem,sizeof(stem),"language_model.model.layers.%u.ple",c->ple_layers[ordinal]);
    for(unsigned i=0;i<2;++i) {
        snprintf(name,sizeof(name),"%s.%s",stem,names[i]);s=lie_weight_index_affine4(idx,name,&w->matrix[i],e);if(s!=LIE_OK)goto error;
        if(lie_affine4_rows(w->matrix[i])!=(i?c->hidden:w->wide) || lie_affine4_columns(w->matrix[i])!=c->ple_dim) { s=fail(e,LIE_INVALID,"PLE projection differs from configuration");goto error; }
    }
    const char *constants[]={"layer_multipliers","ngram_heads_offsets","ngram_heads_vocab_sizes"};
    for(unsigned i=0;i<3;++i) {
        snprintf(name,sizeof(name),"%s.ple_embedding.%s",stem,constants[i]);w->constant[i]=lie_weight_index_find(idx,name);const lie_weight_info *p=lie_weight_index_at(idx,w->constant[i]);
        if(!p || p->dtype!=LIE_WEIGHT_I64 || p->rank!=1 || p->shape[0]!=(i?ni.heads:ni.n)) { s=fail(e,LIE_INVALID,"Invalid PLE I64 hash constants");goto error; }
        w->layout.metadata_bytes+=p->bytes;
    }
    const char *parameters[]={"norm_key.weight","norm_query.weight","norm_conv.weight","conv1d.weight"};
    for(unsigned i=0;i<4;++i) {
        snprintf(name,sizeof(name),"%s.%s",stem,parameters[i]);w->parameter[i]=lie_weight_index_find(idx,name);const lie_weight_info *p=lie_weight_index_at(idx,w->parameter[i]);
        if(!p || p->dtype!=LIE_WEIGHT_BF16 || p->shape[0]!=w->wide || (i<3?p->rank!=1:(p->rank!=3 || p->shape[1]!=w->taps || p->shape[2]!=1))) { s=fail(e,LIE_INVALID,"Invalid PLE normalization or convolution weights");goto error; }
        w->layout.payload_bytes+=p->bytes;
    }
    uint64_t total=0;
    for(unsigned i=0;i<w->shards;++i) {
        snprintf(name,sizeof(name),"%s.ple_embedding.ngram_embedding.shard_%u",stem,i);s=lie_weight_index_affine4(idx,name,&w->table[i],e);if(s!=LIE_OK)goto error;
        if(lie_affine4_columns(w->table[i])!=ni.head_dim) { s=fail(e,LIE_INVALID,"PLE table head width differs from configuration");goto error; }
        total+=lie_affine4_rows(w->table[i]);w->ends[i]=total;
    }
    if(total!=ni.rows) { s=fail(e,LIE_INVALID,"PLE table row count differs from derived n-gram layout");goto error; }
    w->layout.table_bytes=total*(ni.head_dim/2+ni.head_dim/8);
    s=lie_affine4_plan(w->wide,c->ple_dim,0,&w->layout.key_raw,e);if(s!=LIE_OK)goto error;
    s=lie_affine4_plan(w->wide,c->ple_dim,1,&w->layout.key_frag,e);if(s!=LIE_OK)goto error;
    s=lie_affine4_plan(c->hidden,c->ple_dim,0,&w->layout.value_raw,e);if(s!=LIE_OK)goto error;
    s=lie_affine4_plan(c->hidden,c->ple_dim,1,&w->layout.value_frag,e);if(s!=LIE_OK)goto error;
    w->layout.query_norm_offset=(size_t)w->wide*4;w->layout.conv_norm_offset=(size_t)w->wide*8;w->layout.conv_offset=(size_t)w->wide*12;
    w->layout.parameter_bytes=w->layout.conv_offset+(size_t)w->wide*w->taps*2;
    w->layout.payload_bytes+=w->layout.key_raw.bytes+w->layout.value_raw.bytes;*out=w;return LIE_OK;
error:lie_qwen_ple_weights_close(&w);return s;
}
const lie_qwen_ngram *lie_qwen_ple_weights_ngram(const lie_qwen_ple_weights *w) { return w?w->ngram:NULL; }
lie_status lie_qwen_ple_weights_layout(const lie_qwen_ple_weights *w,lie_qwen_ple_weight_layout *out,lie_error *e) {
    if(!w || !out)return fail(e,LIE_INVALID,"Invalid PLE layout request");
    *out=w->layout;return LIE_OK;
}
lie_status lie_qwen_ple_weights_check(lie_qwen_ple_weights *w,lie_error *e) {
    if(!w)return fail(e,LIE_INVALID,"Missing PLE binding");
    w->checked=0;
    lie_qwen_ngram_info ni;lie_qwen_ngram_get_info(w->ngram,&ni,e);const uint64_t *expected[]={ni.multipliers,ni.offsets,ni.sizes};
    unsigned char raw[LIE_QWEN_NGRAM_HEADS*8];
    for(unsigned i=0;i<3;++i) {
        unsigned count=i?ni.heads:ni.n;lie_status s=lie_weight_index_read(w->index,w->constant[i],0,raw,count*8,e);if(s!=LIE_OK)return s;
        for(unsigned j=0;j<count;++j) { uint64_t value=0;for(unsigned k=0;k<8;++k)value|=(uint64_t)raw[j*8+k]<<(8*k);
            if(value!=expected[i][j])return fail(e,LIE_INVALID,"Shipped PLE hash constants differ from derived values"); }
    }
    for(unsigned i=0;i<3;++i) { lie_status s=lie_weight_index_read(w->index,w->constant[i],0,NULL,0,e);if(s!=LIE_OK)return s; }
    w->checked=1;return LIE_OK;
}
lie_status lie_qwen_ple_weights_matrix(const lie_qwen_ple_weights *w,unsigned value,void *out,size_t bytes,lie_error *e) {
    if(!w || value>1)return fail(e,LIE_INVALID,"Invalid PLE projection selection");
    return lie_affine4_read_rows(w->matrix[value],0,lie_affine4_rows(w->matrix[value]),out,bytes,e);
}
lie_status lie_qwen_ple_weights_parameters(const lie_qwen_ple_weights *w,lie_qwen_norm_mode mode,void *out,size_t bytes,lie_error *e) {
    if(!w || !out || (mode!=LIE_QWEN_NORM_SCALE && mode!=LIE_QWEN_NORM_DELTA) || w->layout.parameter_bytes>UINTPTR_MAX-(uintptr_t)out)return fail(e,LIE_INVALID,"Invalid PLE parameter destination or convention");
    if(bytes<w->layout.parameter_bytes)return fail(e,LIE_BUFFER_SMALL,"PLE parameter destination is too small");
    unsigned char raw[4096];
    for(unsigned i=0;i<4;++i) {
        uint64_t total=(uint64_t)w->wide*(i==3?w->taps:1)*2;
        for(uint64_t at=0;at<total;) {
            size_t n=(size_t)(total-at);if(n>sizeof(raw))n=sizeof(raw);
            lie_status s=lie_weight_index_read(w->index,w->parameter[i],at,raw,n,e);if(s!=LIE_OK)return s;
            for(size_t j=0;j<n;j+=2) {
                uint32_t bits=((uint32_t)raw[j]|((uint32_t)raw[j+1]<<8))<<16;float v;memcpy(&v,&bits,4);
                if(!isfinite(v))return fail(e,LIE_INVALID,"Nonfinite PLE normalization or convolution weight");
                if(i==3)memcpy((unsigned char*)out+w->layout.conv_offset+at+j,raw+j,2);
                else { if(mode==LIE_QWEN_NORM_DELTA)v=1.f+v;memcpy(&bits,&v,4);unsigned char *dst=(unsigned char*)out+(size_t)i*w->wide*4+(at+j)*2;for(unsigned k=0;k<4;++k)dst[k]=(unsigned char)(bits>>(k*8)); }
            }
            at+=n;
        }
    }
    for(unsigned i=0;i<4;++i) { lie_status s=lie_weight_index_read(w->index,w->parameter[i],0,NULL,0,e);if(s!=LIE_OK)return s; }
    return LIE_OK;
}
static int overlaps(const void *a,size_t n,const void *b,size_t m) { uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return n && m && x<y+m && y<x+n; }
lie_status lie_qwen_ple_weights_gather_layout(const lie_qwen_ple_weights *w,uint32_t count,lie_affine4_layout *l,size_t *scratch,lie_error *e) {
    if(!w || !scratch)return fail(e,LIE_INVALID,"Invalid PLE gather layout request");
    size_t need;lie_status s=lie_affine4_gather_layout(count,w->head_dim,l,&need,e);if(s!=LIE_OK)return s;
    *scratch=need+(size_t)count*sizeof(lie_affine4_row);return LIE_OK;
}
lie_status lie_qwen_ple_weights_gather_with_io(const lie_qwen_ple_weights *w,const uint64_t *ids,uint32_t count,void *out,size_t bytes,
                                      void *scratch,size_t scratch_bytes,lie_affine4_gather_stats *stats,const lie_io_batch *io,lie_error *e) {
    if(!w || !w->checked)return fail(e,LIE_INVALID,"PLE hash constants have not been verified");
    lie_affine4_layout l;size_t need;lie_status s=lie_qwen_ple_weights_gather_layout(w,count,&l,&need,e);if(s!=LIE_OK)return s;
    size_t id_bytes=(size_t)count*8,map_bytes=(size_t)count*sizeof(lie_affine4_row);
    if(bytes<l.bytes || scratch_bytes<need)return fail(e,LIE_BUFFER_SMALL,"PLE gather storage is too small");
    if(!ids || (uintptr_t)ids%8 || id_bytes>UINTPTR_MAX-(uintptr_t)ids || !scratch || (uintptr_t)scratch%8 || need>UINTPTR_MAX-(uintptr_t)scratch ||
       !out || l.bytes>UINTPTR_MAX-(uintptr_t)out || (stats && ((uintptr_t)stats%_Alignof(lie_affine4_gather_stats) || sizeof(*stats)>UINTPTR_MAX-(uintptr_t)stats)))return fail(e,LIE_INVALID,"Invalid PLE gather spans");
    const void *ptrs[]={ids,out,scratch,stats};const size_t sizes[]={id_bytes,l.bytes,need,stats?sizeof(*stats):0};
    for(unsigned i=0;i<4;++i) {
        if(overlaps(ptrs[i],sizes[i],w,sizeof(*w)))return fail(e,LIE_INVALID,"PLE gather span overlaps binding");
        for(unsigned j=0;j<i;++j)if(overlaps(ptrs[i],sizes[i],ptrs[j],sizes[j]))return fail(e,LIE_INVALID,"PLE gather spans overlap");
    }
    for(unsigned i=0;i<count;++i)if(ids[i]>=w->layout.table_rows)return fail(e,LIE_INVALID,"PLE table row is out of range");
    lie_affine4_row *selection=scratch;
    for(unsigned i=0;i<count;++i) { unsigned lo=0,hi=w->shards;
        while(lo<hi) { unsigned mid=lo+(hi-lo)/2;if(ids[i]<w->ends[mid])hi=mid;else lo=mid+1; }
        selection[i]=(lie_affine4_row){lo,(uint32_t)(ids[i]-(lo?w->ends[lo-1]:0))};
    }
    return lie_affine4_gather_with_io((const lie_affine4 *const*)w->table,w->shards,selection,count,out,bytes,(unsigned char*)scratch+map_bytes,scratch_bytes-map_bytes,stats,io,e);
}
lie_status lie_qwen_ple_weights_gather(const lie_qwen_ple_weights *w,const uint64_t *ids,uint32_t count,void *out,size_t bytes,
                                      void *scratch,size_t scratch_bytes,lie_affine4_gather_stats *stats,lie_error *e) {
    return lie_qwen_ple_weights_gather_with_io(w,ids,count,out,bytes,scratch,scratch_bytes,stats,NULL,e);
}
