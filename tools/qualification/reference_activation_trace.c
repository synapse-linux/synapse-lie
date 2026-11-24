/* SPDX-License-Identifier: MIT */
#include "reference_activation_trace.h"
#ifdef LIE_QUAL_GDN_BOUNDARY
#include "sqlite_gdn_frontier.h"
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum lie_qual_reference_selection lie_qual_reference_activation_slice(
    const struct ggml_tensor *t, const lie_qual_activation_geometry *g, uint64_t batch_rows,
    lie_qual_reference_slice *out) {
    if (!t || !g || !out || g->layers!=48 || !g->width || g->width>32768 ||
        !g->ffn_branches || g->ffn_branches>16 || g->position==UINT64_MAX ||
        !batch_rows || batch_rows>g->position+1 ||
        !memchr(t->name,0,sizeof(t->name)))
        return LIE_QUAL_INVALID;
    static const char *const names[]={"linear_attn_out-","attn_output-","l_last-"};
    unsigned kind=0;
    while (kind<3 && strncmp(t->name,names[kind],strlen(names[kind]))) ++kind;
    if (kind==3) return LIE_QUAL_IGNORE;
    /* GGML names reshape/view nodes after their source. These are not the
     * canonical endpoint: observing them twice would duplicate a layer row.
     * Accept only exact source-derived names and the corresponding view op. */
    if (t->view_src && memchr(t->view_src->name,0,sizeof(t->view_src->name))) {
        const char *suffix = t->op==GGML_OP_RESHAPE ? " (reshaped)" :
                             t->op==GGML_OP_VIEW ? " (view)" :
                             t->op==GGML_OP_PERMUTE ? " (permuted)" :
                             t->op==GGML_OP_TRANSPOSE ? " (transposed)" : NULL;
        if (suffix) {
            const size_t root_length=strlen(t->view_src->name);
            if (!strncmp(t->name,t->view_src->name,root_length)) {
                const char *rest=t->name+root_length,*last=NULL;
                static const char *const generated[]={" (reshaped)"," (view)"," (permuted)"," (transposed)"};
                while (*rest) {
                    unsigned i=0;
                    while (i<4 && strncmp(rest,generated[i],strlen(generated[i]))) ++i;
                    if (i==4) break;
                    last=generated[i];rest+=strlen(last);
                }
                if (!*rest && last && !strcmp(last,suffix)) return LIE_QUAL_IGNORE;
            }
        }
    }
    const char *digits=t->name+strlen(names[kind]);
    if (!*digits || strspn(digits,"0123456789")!=strlen(digits) || strlen(digits)>2)
        return LIE_QUAL_INVALID;
    const unsigned layer=(unsigned)strtoul(digits,NULL,10);
    char canonical[GGML_MAX_NAME];
    int n=snprintf(canonical,sizeof(canonical),"%s%u",names[kind],layer);
    if (n<0 || (size_t)n>=sizeof(canonical) || strcmp(t->name,canonical) || layer>=g->layers)
        return LIE_QUAL_INVALID;
    /* delta-net-base.cpp also tags its pre-normalization, pre-projection
     * [head_dim, value_heads, tokens, sequences] result as "attn_output".
     * At this exact original-model pin that is F32 [128,48,T,1], whereas
     * qwen4exp.cpp tags the projected [hidden,T] endpoint with the same name.
     * Only the latter corresponds to LIE_ACTIVATION_ATTENTION. Never flatten
     * or crop the internal GDN tensor into a purported projected row. */
    if (kind==1 && t->type==GGML_TYPE_F32 && t->ne[0]==128 && t->ne[1]==48 &&
        t->ne[2]>0 && (uint64_t)t->ne[2]==batch_rows && t->ne[3]==1 &&
        t->nb[0]==sizeof(float) && t->nb[1]==128*sizeof(float) &&
        t->nb[2]==128*48*sizeof(float)) return LIE_QUAL_IGNORE;
    const bool ffn=kind==2;
    const uint64_t row_bytes=(uint64_t)g->width*(ffn?g->ffn_branches:1u)*sizeof(float);
    const unsigned axis=ffn?2u:1u;
    if (t->type!=GGML_TYPE_F32 || t->ne[0]!=(int64_t)g->width || t->nb[0]!=sizeof(float) ||
        row_bytes>SIZE_MAX || !row_bytes || t->ne[axis]<=0 ||
        ((uint64_t)t->ne[axis]!=batch_rows && !(ffn && layer==47 && t->ne[axis]==1)) ||
        (ffn && (t->ne[1]!=(int64_t)g->ffn_branches || t->nb[1]!=(size_t)g->width*sizeof(float))) ||
        t->nb[axis]<row_bytes || t->ne[3]!=1 || (!ffn && t->ne[2]!=1))
        return LIE_QUAL_INVALID;
    const uint64_t index=(uint64_t)t->ne[axis]-1;
    if (index && t->nb[axis]>SIZE_MAX/index) return LIE_QUAL_INVALID;
    size_t offset=(size_t)index*t->nb[axis];
    if (offset>SIZE_MAX-(size_t)row_bytes || offset+(size_t)row_bytes>ggml_nbytes(t))
        return LIE_QUAL_INVALID;
    *out=(lie_qual_reference_slice){.layer=layer,.component=ffn?LIE_QUAL_FFN:LIE_QUAL_ATTN,
                                  .offset=offset,.bytes=(size_t)row_bytes};
    return LIE_QUAL_SELECT;
}

bool lie_qual_reference_trace_init(lie_qual_reference_trace *t, lie_qual_activation_trace *sink) {
    if (!t || !sink || !sink->initialized) return false;
    size_t bytes=(size_t)sink->geometry.width*sink->geometry.ffn_branches*sizeof(float);
    float *row=malloc(bytes);
    if (!row) return false;
    *t=(lie_qual_reference_trace){.sink=sink,.row=row,.row_bytes=bytes};
    return true;
}

bool lie_qual_reference_trace_batch(lie_qual_reference_trace *t, uint64_t start, uint64_t count) {
    if (!t || !t->sink || t->failed || t->active || !count || start>UINT64_MAX-count)
        return false;
    const uint64_t target=t->sink->geometry.position, end=start+count;
    if (!t->sink->sealed && start<=target && target<end && target!=end-1)
        return false;
    t->batch_rows=count;
    t->active=!t->sink->sealed && end-1==target;
    return true;
}

void lie_qual_reference_trace_destroy(lie_qual_reference_trace *t) {
    if (!t) return;
#ifdef LIE_QUAL_GDN_BOUNDARY
    free(t->boundary.state);
    free(t->boundary.conv);
#endif
    free(t->row); *t=(lie_qual_reference_trace){0};
}

static void record_failure(lie_qual_reference_trace *t,const struct ggml_tensor *tensor,
    uint32_t reason) {
    if (t->failed) return;
    t->failed=true;t->failure.reason=reason;
    if (!tensor) return;
    t->failure.dtype=(uint32_t)tensor->type;
    for (unsigned i=0;i<4;++i) {
        t->failure.shape[i]=tensor->ne[i];t->failure.strides[i]=tensor->nb[i];
    }
    static const char *const names[]={"linear_attn_out-","attn_output-","l_last-"};
    if (!memchr(tensor->name,0,sizeof(tensor->name))) return;
    for (unsigned i=0;i<3;++i) if (!strncmp(tensor->name,names[i],strlen(names[i]))) {
        t->failure.endpoint=i+1;
        const char *digits=tensor->name+strlen(names[i]);
        if (*digits && strlen(digits)<=2 && strspn(digits,"0123456789")==strlen(digits)) {
            char expected[GGML_MAX_NAME];
            snprintf(expected,sizeof(expected),"%s%u",names[i],(unsigned)strtoul(digits,NULL,10));
            t->failure.canonical_name=!strcmp(expected,tensor->name);
        }
        break;
    }
}

bool lie_qual_reference_trace_callback(struct ggml_tensor *tensor, bool ask, void *data) {
    lie_qual_reference_trace *t=data;
    if (!t || !t->sink || t->failed) return false;
    if (!t->active) return !ask;
#ifdef LIE_QUAL_GDN_BOUNDARY
    bool selected = false;
    if (!lie_qual_sqlite_gdn_batch(t->sink->geometry.position, t->batch_rows) ||
        !lie_qual_observe_gdn_boundary(&t->boundary, tensor, ask, &selected)) {
        record_failure(t,tensor,LIE_QUAL_TRACE_BAD_BUFFER);
        return false;
    }
    if (selected) return true;
#endif
    lie_qual_reference_slice row;
    enum lie_qual_reference_selection selection=lie_qual_reference_activation_slice(tensor,&t->sink->geometry,t->batch_rows,&row);
    if (selection==LIE_QUAL_IGNORE) return !ask;
    if (selection==LIE_QUAL_INVALID || row.bytes>t->row_bytes) {
        record_failure(t,tensor,LIE_QUAL_TRACE_BAD_SLICE);return false;
    }
    if (ask) return true;
    const struct ggml_tensor *storage=tensor;
    for (unsigned i=0;!storage->buffer && storage->view_src && i<16;++i) storage=storage->view_src;
    if (!storage->buffer || ggml_backend_buffer_is_host(storage->buffer) || !tensor->data) {
        record_failure(t,tensor,LIE_QUAL_TRACE_BAD_BUFFER);return false;
    }
    ggml_backend_tensor_get(tensor,t->row,row.offset,row.bytes);
    if (!lie_qual_activation_add(t->sink,row.layer,row.component,t->sink->geometry.position,
                                  t->row,row.bytes/sizeof(float))) {
        record_failure(t,tensor,LIE_QUAL_TRACE_WRITE_FAILED);return false;
    }
    return true;
}
