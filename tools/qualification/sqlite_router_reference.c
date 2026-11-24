/* SPDX-License-Identifier: MIT */
#include "sqlite_router_row.h"
#include "reference_activation_trace.h"
#include <string.h>

extern bool __real_lie_qual_reference_trace_callback(struct ggml_tensor *,bool,void *);

static bool tail(const struct ggml_tensor *t,enum ggml_type type,unsigned width,void *out) {
    if (!t || !out || t->type!=type || t->ne[0]!=width || t->ne[1]!=ROUTE_BATCH ||
        t->ne[2]!=1 || t->ne[3]!=1 || t->nb[0]!=4 || t->nb[1]<width*4u ||
        t->nb[1]>(SIZE_MAX-width*4u)/(ROUTE_BATCH-1u) || !t->data) return false;
    const struct ggml_tensor *root=t;
    for (unsigned i=0;i<16 && !root->buffer && root->view_src;++i) root=root->view_src;
    size_t offset=(ROUTE_BATCH-1u)*t->nb[1];
    if (!root->buffer || ggml_backend_buffer_is_host(root->buffer) ||
        ggml_backend_buffer_get_usage(root->buffer)==GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
        offset+width*4u>ggml_nbytes(t)) return false;
    ggml_backend_tensor_get(t,out,offset,width*4u);
    return true;
}

bool __wrap_lie_qual_reference_trace_callback(struct ggml_tensor *t,bool ask,void *data) {
    lie_qual_reference_trace *trace=data;
    if (!trace || !trace->active || !trace->sink || trace->sink->geometry.position!=ROUTE_POSITION ||
        trace->batch_rows!=ROUTE_BATCH || !t)
        return __real_lie_qual_reference_trace_callback(t,ask,data);
    bool logits=!strcmp(t->name,"ffn_moe_logits-17");
    bool selection=!strcmp(t->name,"ffn_moe_weights-17") && t->op==GGML_OP_GET_ROWS;
    bool weights=!strcmp(t->name,"ffn_moe_weights_norm-17");
    if (!logits && !selection && !weights)
        return __real_lie_qual_reference_trace_callback(t,ask,data);
    if (ask) return true;
    if (logits) {
        if (route_row.projected || t->op!=GGML_OP_MUL_MAT ||
            !tail(t->src[1],GGML_TYPE_F32,ROUTE_WIDTH,route_row.input) ||
            !tail(t,GGML_TYPE_F32,ROUTE_EXPERTS,route_row.logits)) route_row.failed=true;
        else route_row.projected=true;
    } else if (selection) {
        if (route_row.selected || !tail(t->src[1],GGML_TYPE_I32,ROUTE_USED,route_row.ids)) route_row.failed=true;
        else route_row.selected=true;
    } else {
        if (route_row.weighted || t->op!=GGML_OP_DIV ||
            !tail(t,GGML_TYPE_F32,ROUTE_USED,route_row.weights)) route_row.failed=true;
        else route_row.weighted=true;
    }
    return !route_row.failed;
}
