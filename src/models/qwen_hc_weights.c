/* SPDX-License-Identifier: MIT */
/* Normalization classification follows TensorFold family reader.py at
 * 191188075bca56a7c71074a79375eb4c1cb22e1c; bounded C I/O/ambiguity guards are
 * LIE-owned. Copyright (c) 2026 TensorFold contributors; see retained MIT notice. */
#include "lie/qwen_hc_weights.h"
#include "lie/qwen_weight_sources.h"
#include "qwen_weight_names.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
_Static_assert(sizeof(float)==4 && FLT_RADIX==2 && FLT_MANT_DIG==24,"IEEE binary32 required");
struct lie_qwen_hc_weights {
    const lie_weight_index *index;
    lie_affine4 *matrix[3]; /* down, injection (optional), up */
    size_t norm;
    uint32_t wide,inject;
    lie_qwen_hc_weight_layout layout;
};
static lie_status fail(lie_error *e,lie_status s,const char *m) { if (e) snprintf(e->message,sizeof(e->message),"%s",m);return s; }
static int geometry(const lie_qwen_mlx_config *c) {
    return c && c->hidden && c->hidden<=65536 && !(c->hidden%512) && c->hc_streams && c->hc_streams<=8 &&
        !(c->hc_streams&(c->hc_streams-1)) && c->hc_lowrank && c->hc_lowrank<=4096 && !(c->hc_lowrank%32) && c->bits==4 && c->group_size==32;
}
static float bf16(const unsigned char *p) { uint32_t bits=((uint32_t)p[0]|((uint32_t)p[1]<<8))<<16;float v;memcpy(&v,&bits,4);return v; }
static int vector(const lie_weight_info *p,uint32_t n) { return p && p->dtype==LIE_WEIGHT_BF16 && p->rank==1 && p->shape[0]==n; }
static void sort(double *v,unsigned n) {
    for (unsigned i=1;i<n;++i) { double x=v[i];unsigned j=i;while (j && v[j-1]>x) { v[j]=v[j-1];--j; }v[j]=x; }
}
static double median(double *v,unsigned n) { sort(v,n);return n%2?v[n/2]:(v[n/2-1]+v[n/2])/2; }
lie_status lie_qwen_norm_detect(const lie_weight_index *idx,const lie_qwen_mlx_config *c,lie_qwen_norm_convention *out,lie_error *e) {
    if (!idx || !out || !geometry(c) || !c->layers || c->layers>LIE_QWEN_MLX_LAYERS)
        return fail(e,LIE_INVALID,"Invalid Qwen norm calibration configuration");
    uint32_t wide=c->hidden*c->hc_streams;uint64_t total_bytes=(uint64_t)c->layers*wide*2;
    if (total_bytes>16u*1024u*1024u) return fail(e,LIE_RESOURCE_LIMIT,"Qwen norm calibration exceeds 16 MiB payload budget");
    size_t indices[LIE_QWEN_MLX_LAYERS];double means[LIE_QWEN_MLX_LAYERS],lower[LIE_QWEN_MLX_LAYERS],upper[LIE_QWEN_MLX_LAYERS];
    lie_qwen_weight_names names=lie_qwen_weight_names_select(idx);
    for (unsigned layer=0;layer<c->layers;++layer) {
        char name[160];snprintf(name,sizeof(name),"%slayers.%u.attn_hyper_connection.hc_norm.weight",names.model,layer);
        indices[layer]=lie_weight_index_find(idx,name);
        if (!vector(lie_weight_index_at(idx,indices[layer]),wide)) return fail(e,LIE_INVALID,"Missing or invalid Qwen calibration norm vector");
    }
    unsigned surely_above=0,possibly_above=0;double nu=((double)wide+2)*0x1p-24;
    for (unsigned layer=0;layer<c->layers;++layer) {
        double sum=0,magnitude=0;unsigned char raw[4096];
        for (uint64_t offset=0;offset<(uint64_t)wide*2;) {
            size_t n=(size_t)((uint64_t)wide*2-offset);if (n>sizeof(raw)) n=sizeof(raw);
            lie_status s=lie_weight_index_read(idx,indices[layer],offset,raw,n,e);if (s!=LIE_OK) return s;
            for (size_t i=0;i<n;i+=2) { float v=bf16(raw+i);if (!isfinite(v)) return fail(e,LIE_INVALID,"Nonfinite Qwen norm calibration weight");sum+=v;magnitude+=fabs((double)v); }
            offset+=n;
        }
        means[layer]=sum/wide;
        /* Conservative F32 sum/mean interval, independent of the reference's
         * reduction tree. This deliberately rejects uncertain boundary cases. */
        double radius=(nu/(1-nu))*(magnitude/wide)+0x1p-120;
        lower[layer]=means[layer]-radius;upper[layer]=means[layer]+radius;
        surely_above+=lower[layer]>0.5;possibly_above+=upper[layer]>0.5;
    }
    double lo=median(lower,c->layers),hi=median(upper,c->layers),mid=median(means,c->layers);
    lie_qwen_norm_mode mode;
    if (10*surely_above>=9*c->layers && lo>=0.75 && hi<=1.5) mode=LIE_QWEN_NORM_SCALE;
    else if (10*possibly_above<=c->layers && lo>=-0.5 && hi<=0.25) mode=LIE_QWEN_NORM_DELTA;
    else return fail(e,LIE_INVALID,"Ambiguous Qwen normalization convention");
    for (unsigned layer=0;layer<c->layers;++layer) {
        lie_status s=lie_weight_index_read(idx,indices[layer],0,NULL,0,e);if (s!=LIE_OK) return s;
    }
    *out=(lie_qwen_norm_convention){mode,c->layers,total_bytes,means[0],means[c->layers-1],mid,lo,hi};return LIE_OK;
}
void lie_qwen_hc_weights_close(lie_qwen_hc_weights **p) {
    if (p && *p) { for (unsigned i=0;i<3;++i) lie_affine4_close(&(*p)->matrix[i]);free(*p);*p=NULL; }
}
lie_status lie_qwen_hc_weights_open(const lie_weight_index *idx,const lie_qwen_mlx_config *c,const char *stem,unsigned inject,
                                   lie_qwen_hc_weights **out,lie_error *e) {
    if (!idx || !geometry(c) || !stem || !*stem || strlen(stem)>LIE_WEIGHT_NAME_LIMIT-32 || inject>1 || !out || *out)
        return fail(e,LIE_INVALID,"Invalid Qwen HC weight geometry, name or handle");
    lie_qwen_hc_weights *w=calloc(1,sizeof(*w));if (!w) return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate HC weight binding");
    w->index=idx;w->wide=c->hidden*c->hc_streams;w->inject=inject;lie_status s=LIE_OK;char name[LIE_WEIGHT_NAME_LIMIT+1];
    const char *names[]={"input_mix_weight_down","block_inject_weight","input_mix_weight_up"};
    for (unsigned i=0;i<3;++i) {
        if (i==1 && !inject) continue;
        snprintf(name,sizeof(name),"%s.%s",stem,names[i]);s=lie_weight_index_affine4(idx,name,&w->matrix[i],e);if (s!=LIE_OK) goto error;
        if (lie_affine4_rows(w->matrix[i])!=(i==0?c->hc_lowrank:i==1?c->hc_streams:w->wide) ||
            lie_affine4_columns(w->matrix[i])!=(i==2?c->hc_lowrank:w->wide)) {
            s=fail(e,LIE_INVALID,"Qwen HC matrix shape differs from configuration");goto error;
        }
    }
    snprintf(name,sizeof(name),"%s.hc_norm.weight",stem);w->norm=lie_weight_index_find(idx,name);
    if (!vector(lie_weight_index_at(idx,w->norm),w->wide)) { s=fail(e,LIE_INVALID,"Expected Qwen HC BF16 normalization vector");goto error; }
    const lie_affine4 *stack[]={w->matrix[0],w->matrix[1]};
    s=lie_affine4_stack_plan(stack,1+inject,&w->layout.down_raw,e);if (s!=LIE_OK) goto error;
    s=lie_affine4_plan(c->hc_lowrank+inject*c->hc_streams,w->wide,1,&w->layout.down_frag,e);if (s!=LIE_OK) goto error;
    s=lie_affine4_plan(w->wide,c->hc_lowrank,0,&w->layout.up_raw,e);if (s!=LIE_OK) goto error;
    s=lie_affine4_plan(w->wide,c->hc_lowrank,1,&w->layout.up_frag,e);if (s!=LIE_OK) goto error;
    s=lie_affine4_tiled_plan(w->layout.down_raw.rows,w->wide,&w->layout.down_tiled,e);if(s!=LIE_OK)goto error;
    s=lie_affine4_tiled_plan(w->wide,c->hc_lowrank,&w->layout.up_tiled,e);if(s!=LIE_OK)goto error;
    w->layout.scale_bytes=(size_t)w->wide*4;
    w->layout.payload_bytes=w->layout.down_raw.bytes+w->layout.up_raw.bytes+(uint64_t)w->wide*2;
    *out=w;return LIE_OK;
error:lie_qwen_hc_weights_close(&w);return s;
}
lie_status lie_qwen_hc_weights_sources(const lie_qwen_hc_weights *w,lie_qwen_hc_sources *out,lie_error *e) {
    if(!w || !out)return fail(e,LIE_INVALID,"Invalid HC source view request");
    lie_qwen_hc_sources v={.down=w->matrix[0],.inject=w->matrix[1],.up=w->matrix[2]};
    lie_status s=lie_weight_index_component(w->index,w->norm,&v.norm,e);if(s!=LIE_OK)return s;
    *out=v;return LIE_OK;
}
lie_status lie_qwen_hc_weights_layout(const lie_qwen_hc_weights *w,lie_qwen_hc_weight_layout *out,lie_error *e) {
    if (!w || !out) return fail(e,LIE_INVALID,"Invalid HC weight layout request");
    *out=w->layout;return LIE_OK;
}
lie_status lie_qwen_hc_weights_matrix(const lie_qwen_hc_weights *w,unsigned up,void *out,size_t bytes,lie_error *e) {
    if (!w || up>1) return fail(e,LIE_INVALID,"Invalid HC matrix selection");
    const lie_affine4 *stack[]={w->matrix[0],w->matrix[1],w->matrix[2]};
    return lie_affine4_stack_read(stack+(up?2:0),up?1:1+w->inject,out,bytes,e);
}
lie_status lie_qwen_hc_weights_scale(const lie_qwen_hc_weights *w,lie_qwen_norm_mode mode,void *out,size_t bytes,lie_error *e) {
    if (!w || !out || (mode!=LIE_QWEN_NORM_SCALE && mode!=LIE_QWEN_NORM_DELTA) || w->layout.scale_bytes>UINTPTR_MAX-(uintptr_t)out)
        return fail(e,LIE_INVALID,"Invalid HC scale staging request");
    if (bytes<w->layout.scale_bytes) return fail(e,LIE_BUFFER_SMALL,"HC scale destination is too small");
    unsigned char raw[4096];
    for (uint64_t offset=0;offset<(uint64_t)w->wide*2;) {
        size_t n=(size_t)((uint64_t)w->wide*2-offset);if (n>sizeof(raw)) n=sizeof(raw);
        lie_status s=lie_weight_index_read(w->index,w->norm,offset,raw,n,e);if (s!=LIE_OK) return s;
        for (size_t i=0;i<n;i+=2) {
            float v=bf16(raw+i);if (!isfinite(v)) return fail(e,LIE_INVALID,"Nonfinite HC normalization weight");
            if (mode==LIE_QWEN_NORM_DELTA) v=1.0f+v;
            uint32_t bits;memcpy(&bits,&v,4);unsigned char *dst=(unsigned char*)out+2*(offset+i);
            for (unsigned j=0;j<4;++j) dst[j]=(unsigned char)(bits>>(j*8));
        }
        offset+=n;
    }
    return lie_weight_index_read(w->index,w->norm,0,NULL,0,e);
}
